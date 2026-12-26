# Derivatives of analyses

The results of an analysis are differentiable with respect to the values
from which its model is built, i.e. the parameters of the laws, the
loads, the prescribed values, the coefficients of the damping and the
coordinates of the nodes. The derivatives are those of the discrete
problem, i.e. of the results which fempy computes, and they are exact to
the tolerance of Newton's method. They are obtained through all the
steps of an analysis, including the state of the materials, which each
step passes on to the next one. Thus a function which builds an analysis
from its parameters, runs it and returns a result can be differentiated
by the transformations of JAX{footcite:p}`jax2018`. Moreover, the
outputs of an {class}`~fempy.application.Application` are differentiated
by its methods, which also fit the parameters to data:

| Function | Derivatives | Mode |
|---|---|---|
| {func}`jax.jvp`, {func}`jax.jacfwd` | of all the results, along the given directions of the parameters | forward |
| {func}`jax.vjp`, {func}`jax.grad`, {func}`jax.jacrev` | of a result, with respect to all the parameters | reverse |
| {meth}`Application.jacobian <fempy.application.Application.jacobian>`, {meth}`Application.grad <fempy.application.Application.grad>` | of an output at a point | forward or reverse |
| {meth}`Application.jacobian_batch <fempy.application.Application.jacobian_batch>`, {meth}`Study.jacobians <fempy.application.Study.jacobians>` | of an output at many points at once | forward or reverse |
| {meth}`Application.objective <fempy.application.Application.objective>` | of a scalar output, in the unit coordinates of the parameters | forward or reverse |
| {meth}`Application.fit <fempy.application.Application.fit>`, {meth}`Application.fit_batch <fempy.application.Application.fit_batch>` | of the residuals of a least squares fit | forward or reverse |

In what follows, the derivatives of a single step are derived first.
Then they are carried through the history of an analysis, in the forward
and in the reverse mode, and the costs of both modes are compared. Next,
the smoothness of the results with respect to the parameters is
discussed, followed by the derivatives with respect to the geometry and
by those at many points at once. Finally, the derivatives are applied to
the fits of the parameters to data. The steps are those of [Time
integration](time-integration.md#steps), solved as described in
[Nonlinear solution](nonlinear-solution.md), and the notation follows
[Notation and conventions](../notation.md).

## Derivatives of a step

Let $\boldsymbol{\theta}$ denote the vector of the parameters, and let
$\mathbf{h}_n$ collect all that an analysis keeps after the step to
$t_n$, i.e. the solution $\mathbf{u}_n$, its velocity and acceleration,
the internal variables of the laws at the Gauss points and the values
which the integrator needs in the next step. A step to $t_{n+1}$ then
solves the system of Eq. {eq}`ti-step` and updates the history:

$$
\mathbf{r}(\mathbf{u}_{n+1}, \mathbf{h}_n, \boldsymbol{\theta}) = \mathbf{0},
\qquad
\mathbf{h}_{n+1} = \mathcal{H}(\mathbf{u}_{n+1}, \mathbf{h}_n, \boldsymbol{\theta}),
$$ (dr-step)

where $\mathbf{r}$ is the residual of the step, and the update
$\mathcal{H}$ comprises the state update of the laws and the formulas of
the integrator for the rates. The prescribed values $\bar{\mathbf{u}}_p$
at $t_{n+1}$ may depend on $\boldsymbol{\theta}$ as well. The residual
is solved by Newton's method, whose iterations depend on the start, on
the line search and on the step halvings. The derivative of the
solution, however, does not depend on the way in which the solution has
been found. By the implicit function theorem, the tangent
$\mathrm{d}\mathbf{u}_{n+1}$ of the solution along a direction
$\mathrm{d}\boldsymbol{\theta}$ of the parameters follows from the
derivative of Eq. {eq}`dr-step` at the solution:

$$
\mathbf{K} \, \mathrm{d}\mathbf{u}_{n+1} = -\frac{\partial \mathbf{r}}{\partial \mathbf{h}_n} \, \mathrm{d}\mathbf{h}_n - \frac{\partial \mathbf{r}}{\partial \boldsymbol{\theta}} \, \mathrm{d}\boldsymbol{\theta},
\qquad
\mathrm{d}\mathbf{u}_p = \frac{\partial \bar{\mathbf{u}}_p}{\partial \boldsymbol{\theta}} \, \mathrm{d}\boldsymbol{\theta},
$$ (dr-tangent)

where $\mathbf{K} = \partial \mathbf{r} / \partial \mathbf{u}_{n+1}$ is
the step matrix and $\mathrm{d}\mathbf{h}_n$ is the tangent of the
history, discussed in the next section. The system is solved for the
free degrees of freedom, as in Eq. {eq}`ls-system`, so that the tangents
$\mathrm{d}\mathbf{u}_p$ of the prescribed values enter its right-hand
side. Thus the tangent of a step costs a single linear solve, whatever
the number of the iterations. In fempy, this rule is declared to JAX as
the derivative of {func}`~fempy.solvers.newton` (`jax.custom_jvp`), and
the iterations themselves are never differentiated. The products on the
right-hand side are the tangents of the residual, which JAX evaluates in
the forward mode through the assembly and the laws, without forming the
matrices $\partial \mathbf{r} / \partial \mathbf{h}_n$ and $\partial
\mathbf{r} / \partial \boldsymbol{\theta}$. The solve reuses the
factorization of the last iteration, refined by Eq. {eq}`ls-refine`, as
described in [Derivatives of the
solution](linear-solvers.md#derivatives-of-the-solution). The
iterations, on the other hand, run on concrete values, outside the
transformations. Therefore a function which takes nonlinear steps is
differentiated as it is, and not within `jax.jit`.

It should be noted that Eq. {eq}`dr-tangent` needs the exact derivative
of the residual. Newton's method with an approximate matrix would still
converge to the same solution, but the same matrix in Eq.
{eq}`dr-tangent` would give wrong derivatives. In fempy, $\mathbf{K}$ is
always the exact derivative, obtained by automatic differentiation
together with the consistent tangents of the laws (see [Residual and
tangent](discretization.md#residual-and-tangent)). Moreover, the
constraints which border the system, i.e. the Lagrange multipliers, the
macroscopic gradient and the global unknowns, add their unknowns to
$\mathbf{u}_{n+1}$ and their equations to $\mathbf{r}$. Equation
{eq}`dr-tangent` then becomes the bordered system of Eq.
{eq}`ct-macro-border`, which is solved by its Schur complement, as
described in [Derivatives of the
solution](constraints.md#derivatives-of-the-solution). The given
components of a Macro and of a Global are then parameters of the step,
like the prescribed values.

The rule of Eq. {eq}`dr-tangent` is itself written in the operations of
JAX, the solve included. Therefore it can be differentiated in turn, and
the second derivatives are obtained by nesting the transformations, e.g.
`jax.jacfwd(jax.grad(f))`. This gives, for instance, the derivatives of
an apparent stiffness of a cell, which is itself a derivative of the
stress with respect to the strain, with respect to the parameters of the
cell. Each further order takes further solves with the same matrix.

The derivatives are exact for the solution of $\mathbf{r} = \mathbf{0}$.
Newton's method, however, satisfies this equation only to the tolerance
of its test of convergence (see [Test of
convergence](nonlinear-solution.md#test-of-convergence)), and Eq.
{eq}`dr-tangent` is evaluated at the last iterate. The error of the
derivatives is therefore of the order of that of the solution. As an
example, let us consider the necked bar of Mises material described in
the next section, which is loaded and unloaded in ten steps. The
derivatives of its reaction with respect to $E$, the yield stress
$\sigma_y$ and the hardening modulus $H$ at all the steps, obtained with
several tolerances, differ from those obtained with the default
tolerance $10^{-10}$ as follows (the largest difference, relative to the
largest derivative with respect to the same parameter):

| tolerance | $10^{-4}$ | $10^{-6}$ | $10^{-8}$ |
|---|---|---|---|
| difference | $5.8 \cdot 10^{-5}$ | $1.5 \cdot 10^{-7}$ | $6.3 \cdot 10^{-14}$ |

Thus the derivatives have about as many correct digits as the solution.
Moreover, owing to the quadratic convergence, the last iterate is
usually much more accurate than the tolerance. Here, the tolerance
$10^{-8}$ already gives the derivatives to round-off. With an iterative
solver, the tangent solves are converged to the tolerance of the solver
as well.

## Derivatives through the history

After the step, the tangent of the history follows from the derivative
of the update in Eq. {eq}`dr-step`:

$$
\mathrm{d}\mathbf{h}_{n+1} = \frac{\partial \mathcal{H}}{\partial \mathbf{u}_{n+1}} \, \mathrm{d}\mathbf{u}_{n+1} + \frac{\partial \mathcal{H}}{\partial \mathbf{h}_n} \, \mathrm{d}\mathbf{h}_n + \frac{\partial \mathcal{H}}{\partial \boldsymbol{\theta}} \, \mathrm{d}\boldsymbol{\theta}.
$$ (dr-update)

The state update of a law is a function of JAX, and its tangent is
evaluated in the forward mode. Where the update solves a local problem,
e.g. the return mapping of a plastic law, it is differentiated by the
implicit function theorem as well, at the converged solution of the
local iterations (`jax.lax.custom_root`, see [Consistent tangent and
derivatives](../laws/plasticity.md#consistent-tangent-and-derivatives)).
Likewise, the rates of the integrators are affine in $\mathbf{u}_{n+1}$
and in the kept values, so that their tangents are exact. Equations
{eq}`dr-tangent` and {eq}`dr-update`, applied step by step from the
tangent $\mathrm{d}\mathbf{h}_0$ of the initial state, carry the
tangents through the whole analysis. This is the direct differentiation
method of the sensitivity analysis in nonlinear
mechanics{footcite:p}`kleiber1995,michaleris1994`. In fempy, it is the
forward mode of automatic differentiation{footcite:p}`griewank2008`,
applied to the run of the analysis with the rule of Eq. {eq}`dr-tangent`
in each step. Several directions, e.g. the columns of a Jacobian, are
carried together. Equation {eq}`dr-tangent` then has a right-hand side
for each direction, and all of them are solved with one factorization.
The runs of steps which are compiled as one loop (see
[Steps](time-integration.md#steps)) are differentiated in the same way,
inside the loop, with the kept factorization of their step matrix.

As an example, let us consider a strip of $10 \times 1$ with a neck at
its middle, where its height is reduced by 20 %. It is held on rollers
at its left end and at its bottom, which is a plane of symmetry, and it
is meshed by $40 \times 4$ quad8 elements in plane strain (1138 degrees
of freedom). The material follows the criterion of von Mises with linear
isotropic hardening, with $E = 200000$, $\nu = 0.3$, $\sigma_y = 250$
and $H = 2000$. The right end is pulled by the prescribed displacement
$\bar{u}(t)$, which is raised to 0.02, brought back to zero and then
raised to 0.03, in ten steps. The reaction $R$ of the right end and its
derivatives, multiplied by the values of the parameters, are as follows:

| $t$ | $\bar{u} / 0.02$ | $R$ | $E \, \partial R / \partial E$ | $\sigma_y \, \partial R / \partial \sigma_y$ | $H \, \partial R / \partial H$ |
|---|---|---|---|---|---|
| 0.25 | 0.25 | 105.1 | 105.1 | 0 | 0 |
| 0.50 | 0.50 | 210.1 | 206.2 | 3.9 | 0.003 |
| 0.75 | 0.75 | 257.0 | 20.9 | 233.9 | 2.3 |
| 1.00 | 1.00 | 262.8 | 12.1 | 245.1 | 5.5 |
| 1.25 | 0.75 | 157.7 | -93.0 | 245.1 | 5.5 |
| 1.50 | 0.50 | 52.6 | -198.1 | 245.1 | 5.5 |
| 1.75 | 0.25 | -52.6 | -303.3 | 245.1 | 5.5 |
| 2.00 | 0 | -157.6 | -405.6 | 242.6 | 5.4 |
| 2.50 | 0.75 | 157.8 | -90.2 | 242.6 | 5.4 |
| 3.00 | 1.50 | 270.3 | 9.2 | 250.1 | 10.9 |

While the bar is elastic, the reaction is proportional to $E$, and its
derivatives with respect to $\sigma_y$ and $H$ vanish. Once the neck
yields, the reaction is governed by $\sigma_y$. During the unloading,
which is elastic, the reaction changes by the elastic stiffness only.
Its derivatives with respect to $\sigma_y$ and $H$ therefore keep their
values from the end of the loading, which the internal variables carry
over, while that with respect to $E$ follows the elastic change. At $t =
2$, the plastic elongation of the neck makes the bar compressed, and the
neck yields again, this time in compression. Moreover, the reaction is
homogeneous of the first degree in $(E, \sigma_y, H)$, since at a given
displacement all the stresses scale with these three parameters
together. By Euler's theorem, the last three columns thus sum to $R$:

$$
E \, \frac{\partial R}{\partial E} + \sigma_y \, \frac{\partial R}{\partial \sigma_y} + H \, \frac{\partial R}{\partial H} = R,
$$ (dr-euler)

which they do at every step to $2 \cdot 10^{-11}$ of the largest
reaction. This identity holds only if the derivatives are carried
exactly through the whole history, the yielding in compression included.

### Reverse mode

In the reverse mode, the derivatives of a scalar result $y$ with respect
to all the parameters are obtained by a single pass backwards over the
steps. Let the star denote, as in Eq. {eq}`ls-derivatives`, the
derivative of $y$ with respect to a quantity. The pass starts from
$\mathbf{h}^*_N = \partial y / \partial \mathbf{h}_N$ and
$\boldsymbol{\theta}^* = \partial y / \partial \boldsymbol{\theta}$,
where $N$ is the last step, and for $n = N-1, \dots, 0$ it solves the
*adjoint* problem of each step:

$$
\begin{aligned}
\mathbf{K}^T \boldsymbol{\psi}_{n+1} &= \left( \frac{\partial \mathcal{H}}{\partial \mathbf{u}_{n+1}} \right)^T \mathbf{h}^*_{n+1}, \\
\mathbf{h}^*_n &\leftarrow \mathbf{h}^*_n + \left( \frac{\partial \mathcal{H}}{\partial \mathbf{h}_n} \right)^T \mathbf{h}^*_{n+1} - \left( \frac{\partial \mathbf{r}}{\partial \mathbf{h}_n} \right)^T \boldsymbol{\psi}_{n+1}, \\
\boldsymbol{\theta}^* &\leftarrow \boldsymbol{\theta}^* + \left( \frac{\partial \mathcal{H}}{\partial \boldsymbol{\theta}} \right)^T \mathbf{h}^*_{n+1} - \left( \frac{\partial \mathbf{r}}{\partial \boldsymbol{\theta}} \right)^T \boldsymbol{\psi}_{n+1},
\end{aligned}
$$ (dr-adjoint)

where $\boldsymbol{\psi}_{n+1}$ is the adjoint solution of the step, and
$\mathbf{h}^*_n$ starts from the derivative of $y$ with respect to the
results of the step to $t_n$, if $y$ depends on them. This is the
adjoint method of the sensitivity
analysis{footcite:p}`michaleris1994,tortorelli1994`. In fempy, JAX
obtains Eq. {eq}`dr-adjoint` by transposing the rules of the forward
mode. The solve of Eq. {eq}`dr-tangent` becomes a solve with
$\mathbf{K}^T$, which reuses the factorization of the step as well, and
the products become their transposes. However, these products need the
linearization of every step at its solution, and they are needed in the
backward order. Therefore the forward run keeps what they need, for all
its steps, until the backward pass. The memory of the reverse mode thus
grows with the number of the steps, while that of the forward mode does
not. For instance, in the FWD test described below, with 5916 degrees of
freedom, the reverse mode keeps 0.38 MB per step, mostly vectors of the
size of $\mathbf{u}$ and the state of the viscoelastic layer, besides 42
MB for the run as a whole.

A result with several components, e.g. an output at all the steps, needs
a backward pass for each component. In fempy, the passes of all the
components are made together (`jax.vmap` of the pullback), so that the
transposed solves of a step have a right-hand side for each component.

## Cost of the derivatives

The costs of the derivatives, as multiples of the time of a plain run,
are given in the table below for two analyses. The first one is the
necked bar of the previous section, with ten nonlinear steps, each
taking about five iterations. The second one is the FWD test of
{doc}`/examples/fwd`, with 943 quad8 elements (5916 degrees of freedom)
and 120 linear steps of the generalized-alpha method, compiled as one
loop. Its derivatives are those of the deflections of nine geophones
with respect to the stiffness of the asphalt, the moduli of the base and
the subgrade, and the damping ratio $\zeta$, i.e. those at all the steps
in the forward mode, and those of their peaks in the reverse mode. The
first derivative of a model compiles its functions, which takes several
seconds more. The times below are those of the next ones, measured on 24
cores of a Xeon Gold 5220R with PARDISO.

| analysis | plain run | forward, 1 direction | forward, $k$ directions | reverse, 1 component | reverse, $m$ components |
|---|---|---|---|---|---|
| necked bar, $(\sigma_y, H)$ | 0.24 s | 1.8 | 2.0 ($k = 2$) | 2.2 | 4.9 ($m = 10$) |
| necked bar, $(E, \sigma_y, H)$ | 0.24 s | 1.8 | 2.0 ($k = 3$) | 2.3 | 5.4 ($m = 10$) |
| FWD test | 0.58 s | 1.9 | 3.9 ($k = 4$), 5.7 ($k = 8$) | 2.9 | 6.6 ($m = 9$) |

In the nonlinear steps of the bar, the forward mode costs about two
plain runs, whatever the number of the directions. Each step takes
several iterations, each with a new factorization, while the tangents of
all the directions are a single solve with the kept one. The rest of the
cost is that of the tangents of the residual and of the state update,
which are evaluated once per step. The reverse mode costs about as much
for a single component, and each further component adds a third of a
run. The costs are nearly the same when the stiffness of the plastic law
is among the parameters. The stiffness made by
{func}`~fempy.materials.isotropic` is known to be isotropic also when it
is traced, so that the return mapping keeps its closed form (see [Radial
return](../laws/plasticity.md#radial-return)). Any other traced
stiffness takes the local iterations instead, which makes the
derivatives more than three times as costly. On the other hand, in the
footing of {doc}`/examples/footing`, whose steps take about eleven
iterations each, the derivatives with respect to the cohesion $c$, the
friction angle $\varphi$ and $E$ cost about one plain run in both modes.

In the linear steps of the FWD test, a step is itself a single solve
with the kept factorization. Each direction of the forward mode
therefore costs about as much as a step, i.e. 0.5 to 0.7 of a run here,
since it needs a solve and the tangents of the residual of its own. Each
further component of the reverse mode costs about half a run, nearly
independently of the number of the parameters. Thus the forward mode is
cheaper as long as the parameters are not more numerous than the
components of the result, and it does not keep the steps in memory. For
this reason, it is the default mode of the methods of an
{class}`~fempy.application.Application`. The reverse mode pays off for a
scalar result of many parameters, e.g. a misfit or an objective of a
design. With an iterative solver, each direction of the forward mode
needs a solve of its own in each step. The reverse mode then usually
pays off already for a scalar of a few parameters.

## Smoothness of the results

The derivatives exist where the results are smooth functions of the
parameters. The results of an inelastic analysis, however, are only
piecewise smooth. A Gauss point which starts to yield in a step, or
stops, changes the branch of its law, i.e. from the elastic to the
plastic one or back, and the derivative of its stress jumps. The
derivative which fempy returns is that of the branches taken by the run,
i.e. a one-sided derivative where the run lies on the boundary between
two branches. In a mesh, the points change their branches at many values
of the parameters. Each change is, however, a jump of the derivative at
a single point, of the order of its share in the result. Therefore the
first derivatives of the results are nearly continuous, whereas the
second derivatives contain these jumps.

This has to be kept in mind when the derivatives are compared with
finite differences. For the necked bar of the table above, the central
differences with the step $h$, given relative to the value $\theta$ of
the parameter, differ from the derivatives as follows (the largest
difference over the ten steps, relative to the largest derivative with
respect to the same parameter):

| $h / \theta$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ |
|---|---|---|---|---|---|---|---|
| $E$ | $1.4 \cdot 10^{-3}$ | $2.0 \cdot 10^{-5}$ | $2.2 \cdot 10^{-9}$ | $4.5 \cdot 10^{-9}$ | $1.3 \cdot 10^{-7}$ | $8.2 \cdot 10^{-7}$ | $5.3 \cdot 10^{-6}$ |
| $\sigma_y$ | $2.1 \cdot 10^{-3}$ | $4.8 \cdot 10^{-5}$ | $4.2 \cdot 10^{-6}$ | $1.2 \cdot 10^{-9}$ | $6.8 \cdot 10^{-9}$ | $8.7 \cdot 10^{-8}$ | $3.9 \cdot 10^{-7}$ |
| $H$ | $3.2 \cdot 10^{-4}$ | $3.3 \cdot 10^{-4}$ | $3.9 \cdot 10^{-9}$ | $2.2 \cdot 10^{-8}$ | $2.2 \cdot 10^{-7}$ | $2.0 \cdot 10^{-6}$ | $2.0 \cdot 10^{-5}$ |

The differences agree with the derivatives to about $10^{-9}$ only in a
narrow range of the steps. The larger steps are dominated by the
truncation error and by the changes of the branches, which do not
decrease with $h$, e.g. those of $H$ at $10^{-2}$ and $10^{-3}$, and the
smaller ones by the round-off of the solution, which the differences
divide by $h$. The derivatives, on the other hand, need no step. The
second derivatives are affected even more. Those of the last reaction
with respect to $(\sigma_y, H)$, obtained by `jax.jacfwd(jax.grad(f))`
and by `jax.jacfwd(jax.jacfwd(f))`, agree to $6 \cdot 10^{-14}$, and
they agree with the differences of the gradient with the step $10^{-5}
\, \theta$ to $6 \cdot 10^{-8}$. However, the differences with the steps
from $10^{-4} \, \theta$ to $10^{-2} \, \theta$ cross the yielding of
single points, and they differ from the derivatives by 35 % to a factor
of 13.

The lengths of the steps are not differentiated. The step cuts, as well
as the steps chosen by {meth}`Analysis.advance
<fempy.analysis.Analysis.advance>`, are decided by the run from its
iterations, and the derivatives are those of the steps which it has
taken. Moreover, a function of the results which is not smooth, e.g. the
time of a peak, has no useful derivative. Such an output of an
application is declared by `Output(..., smooth=False)`, and its
derivatives are refused. On the other hand, the maximum over the steps,
e.g. a peak deflection, has the derivative of the step at which it is
attained. Finally, the failure criterion of an application is not
differentiated. A plain run up to the last step needed checks it first,
and a run which fails, or does not converge, has no derivatives.

## Derivatives with respect to the geometry

The coordinates of the nodes are values of a model like the others, and
they are traced by JAX (see {class}`~fempy.domain.Domain`). A parameter
which moves the nodes, e.g. the depth of a neck, the thickness of a
layer or the size of a cell, is therefore differentiated as well. The
mesh keeps its connectivity, so that the derivative is that of the nodes
moved continuously with the parameter, e.g. by `d.replace(coors=...)`.
The derivatives then enter through the geometry of the elements, i.e.
their Jacobians and the weights of the integration, and through the
loads and the measure of the domain. For the necked bar, with its nodes
moved by $x_2 \, (1 - \alpha \, \mathrm{e}^{-(x_1 - 5)^2})$, the
derivatives of the reaction with respect to the depth $\alpha$ of the
neck agree in the forward and the reverse mode to $5 \cdot 10^{-14}$,
and with the central differences to $4 \cdot 10^{-9}$.

However, some constraints compute their geometry in NumPy when they are
made. The derivatives therefore leave out the pairing and the offsets of
the ties and the default volume of a cell. They also leave out the
operators of the average and of the rigid motions of the minimal and the
generalized conditions, and the normals of the springs of the latter.
They are exact as long as the moved nodes do not change these, e.g. for
an interface which moves inside a cell (see [Derivatives of the
solution](constraints.md#derivatives-of-the-solution)).

## Many points at once

A study needs the derivatives at many points of the parameters, e.g. for
an analysis of the sensitivity or for a surrogate trained on the
derivatives. {meth}`Application.jacobian_batch
<fempy.application.Application.jacobian_batch>` computes them together.
The runs of the points are stepped at once, their compiled steps as one
loop vectorized over the points (`jax.vmap`), and their linear systems
are solved together, by one batched factorization of cuDSS on a GPU or
by PARDISO on threads. In the forward mode, the directions of all the
points are carried by one run, and in the reverse mode, the backward
passes of all the points and components are made together. The structure
of the run is planned on a *twin* of each point, i.e. an analysis built
at its plain values, so that the traced points are stepped like the
plain ones. On a V100S GPU, the Jacobians of the FWD test with respect
to its four parameters, i.e. those of the histories in the forward mode
and of their peaks in the reverse mode, as above, cost per point:

| points at once | 1 | 4 | 16 |
|---|---|---|---|
| forward, cuDSS | 0.84 s | 0.35 s | 0.26 s |
| reverse, cuDSS | 1.56 s | 0.75 s | 0.62 s |
| forward, PARDISO | 1.09 s | 0.49 s | 0.40 s |
| reverse, PARDISO | 1.57 s | 0.88 s | 0.70 s |

A plain run of a single point takes 0.35 s there with cuDSS. Thus in a
batch of sixteen points, the Jacobian of all the histories costs less
than a plain run alone. On the CPU, however, a batch of four points
costs 2.5 s per point, as much as a single point, since the work of each
point remains. There the points are rather spread over the workers.
Finally, {meth}`Study.jacobians <fempy.application.Study.jacobians>`
stores the derivatives of the points next to their runs, computed one by
one, by workers or in batches.

## Fits of parameters

The derivatives give the Jacobian of the least squares fits of
{meth}`Application.fit <fempy.application.Application.fit>`. The free
parameters are fitted in their unit coordinates $\mathbf{z}$ (see
{class}`~fempy.application.Parameter`), given by:

$$
\theta_j = \theta_j^{lo} + z_j \left( \theta_j^{hi} - \theta_j^{lo} \right)
\quad \text{or} \quad
\theta_j = \theta_j^{lo} \left( \theta_j^{hi} / \theta_j^{lo} \right)^{z_j},
$$ (dr-unit)

in the linear and in the logarithmic scale, respectively, so that $0 \le
z_j \le 1$ within the bounds $\theta_j^{lo}$ and $\theta_j^{hi}$ of the
parameter. The sum of the squares of the weighted residuals of the
output $\mathbf{y}$ against the data $\mathbf{d}$:

$$
\Phi(\mathbf{z}) = \frac{1}{2} \sum_{i=1}^{m} \rho_i^2,
\qquad
\rho_i = \frac{y_i(\boldsymbol{\theta}(\mathbf{z})) - d_i}{\sigma_i},
$$ (dr-lsq)

where $m$ is the number of the data and $\sigma_i$ are their standard
deviations, is minimized within the unit cube by the trust region
reflective method{footcite:p}`branch1999` of
{func}`scipy.optimize.least_squares`. Each evaluation is a single
differentiated run, which gives the residuals together with their
Jacobian $\mathbf{J} = \partial \boldsymbol{\rho} / \partial
\boldsymbol{\theta}$. The latter is multiplied by the derivatives of Eq.
{eq}`dr-unit`, i.e. by $\theta_j^{hi} - \theta_j^{lo}$ in the linear
scale and by $\theta_j \ln(\theta_j^{hi} / \theta_j^{lo})$ in the
logarithmic one. Thus the fit needs no finite differences, which would
take at least one run per parameter. At the solution, the covariance of
the $k$ fitted parameters is that of the linearized
problem{footcite:p}`bates1988`:

$$
\operatorname{Cov}(\boldsymbol{\theta}) = \left( \mathbf{J}^T \mathbf{J} \right)^{-1},
\qquad
s^2 = \frac{2 \, \Phi}{m - k},
$$ (dr-cov)

which holds if $\sigma_i$ are the standard deviations of the noise in
the data. If they are only weights, the covariance is multiplied by
$s^2$. A prior of the parameters, i.e. their mean $\mathbf{z}_{prior}$
and the matrix $\mathbf{L}$, adds the residuals $\mathbf{L} \,
(\mathbf{z} - \mathbf{z}_{prior})$ to those of the data, and the
covariance becomes that of the posterior{footcite:p}`tarantola2005`,
with $\mathbf{J}^T \mathbf{J}$ augmented by the term of the prior.
Finally, the singular values of $\mathbf{J}$ with each column multiplied
by its parameter, i.e. of the derivatives with respect to the relative
changes of the parameters, show what the data identify. A small singular
value $\omega$ means that a relative change of the parameters along its
singular vector by $1/\omega$ moves the residuals by about one standard
deviation of the data. {meth}`Application.fit_batch
<fempy.application.Application.fit_batch>` fits many problems at once,
e.g. the tests at many points of a road, and their evaluations of each
round are made as one batch of Jacobians.

As an example, let us fit the four parameters of the FWD test to
synthetic data, i.e. to the deflections computed at known values of the
parameters, with a noise of 1 μm added. The fits start from three
points, off by factors between 0.5 and 2. When the whole histories at
the nine geophones are fitted ($m = 1080$), all three fits converge to
the same values in 7 to 9 evaluations, which differ from the true ones
by at most 1.3 of their standard deviations. The fit of the peaks alone,
i.e. of the classical deflection basin ($m = 9$), converges as well, in
8 to 19 evaluations. However, it hardly identifies the damping, as the
standard deviations, relative to the true values, show:

| data | stiffness | $E_{base}$ | $E_{subgrade}$ | $\zeta$ | condition number |
|---|---|---|---|---|---|
| histories | 0.44 % | 0.33 % | 0.09 % | 1.2 % | 30 |
| peaks | 3.8 % | 2.9 % | 2.3 % | 115 % | 449 |

The condition number is that of the scaled Jacobian. The smallest
singular value of the peaks, equal to 0.87, belongs mostly to $\zeta$,
whose change by 100 % thus moves the basin by less than the noise. The
histories, on the other hand, see the damping in the shape and in the
delays of the pulses. Their fit, however, needs the derivatives through
all the steps of the dynamic analysis.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\boldsymbol{\theta}$, $\theta_j$, $\theta$ | vector of the parameters, and the value of one of them | {class}`~fempy.application.Parameter`, `params` of {meth}`Application.fit <fempy.application.Application.fit>` |
| $\mathbf{h}_n$ | history after the step to $t_n$ | |
| $\mathbf{u}_n$ | solution of the step to $t_n$, i.e. the vector of the nodal unknowns | `u` of {func}`~fempy.solvers.newton` |
| $\mathbf{r}$ | residual of a step, Eq. {eq}`dr-step` | {func}`~fempy.assembly.residual` |
| $\mathcal{H}$ | update of the history, Eq. {eq}`dr-step` | |
| $\mathbf{u}_p$, $\bar{\mathbf{u}}_p$ | prescribed degrees of freedom and their prescribed values | `fixed` of {func}`~fempy.solvers.newton`, {class}`~fempy.constraints.Dirichlet` |
| $\mathrm{d}(\cdot)$, $\mathrm{d}\boldsymbol{\theta}$ | tangent along a direction $\mathrm{d}\boldsymbol{\theta}$ of the parameters, Eq. {eq}`dr-tangent` | {func}`jax.jvp` |
| $\mathbf{K}$ | step matrix, $\partial \mathbf{r} / \partial \mathbf{u}_{n+1}$ | `K` of {func}`~fempy.solvers.solve`, {func}`~fempy.assembly.tangent` |
| $\sigma_y$ | yield stress | `sy` of {class}`~fempy.materials.Mises` |
| $H$ | modulus of isotropic hardening | `H` of {class}`~fempy.materials.Plastic` |
| $\bar{u}$ | prescribed displacement of the right end of the necked bar | `value` of {class}`~fempy.constraints.Dirichlet` |
| $R$ | reaction of the right end of the necked bar | {attr}`Analysis.reaction <fempy.analysis.Analysis.reaction>` |
| $y$ | scalar result of an analysis | |
| $(\cdot)^*$ | adjoint, i.e. the derivative of $y$ with respect to a quantity | {func}`jax.vjp` |
| $N$ | last step | |
| $\boldsymbol{\psi}_{n+1}$ | adjoint solution of a step, Eq. {eq}`dr-adjoint` | |
| $\zeta$ | damping ratio of the FWD test | |
| $k$ | number of the directions of the forward mode, or of the fitted parameters | |
| $m$ | number of the components of a result, or of the data | `m` of {class}`~fempy.application.Fit` |
| $c$, $\varphi$ | cohesion and friction angle | `c`, `phi` of {class}`~fempy.materials.MohrCoulomb` |
| $h$ | step of the finite differences | |
| $\alpha$ | depth of the neck, relative to the height of the bar | |
| $\mathbf{z}$, $z_j$ | unit coordinates of the parameters, Eq. {eq}`dr-unit` | `z` of {class}`~fempy.application.Fit`, {meth}`Parameter.to_unit <fempy.application.Parameter.to_unit>` |
| $\theta_j^{lo}$, $\theta_j^{hi}$ | bounds of a parameter | `bounds` of {class}`~fempy.application.Parameter` |
| $\mathbf{y}$, $y_i$ | output fitted to the data | {class}`~fempy.application.Output`, `value` of {class}`~fempy.application.Fit` |
| $\mathbf{d}$, $d_i$ | data | `data` of {meth}`Application.fit <fempy.application.Application.fit>` |
| $\Phi$ | half the sum of the squares of the weighted residuals, Eq. {eq}`dr-lsq` | `cost` of {class}`~fempy.application.Fit` |
| $\boldsymbol{\rho}$, $\rho_i$ | weighted residuals | `residuals` of {class}`~fempy.application.Fit` |
| $\sigma_i$ | standard deviations of the data | `sigma` of {meth}`Application.fit <fempy.application.Application.fit>` |
| $\mathbf{J}$ | Jacobian of the residuals, $\partial \boldsymbol{\rho} / \partial \boldsymbol{\theta}$ | `J` of {class}`~fempy.application.Fit` |
| $\operatorname{Cov}(\boldsymbol{\theta})$ | covariance of the fitted parameters, Eq. {eq}`dr-cov` | `cov` of {class}`~fempy.application.Fit` |
| $s^2$ | variance factor, Eq. {eq}`dr-cov` | `chi2_dof` of {class}`~fempy.application.Fit` |
| $\mathbf{z}_{prior}$ | mean of the prior | `mean` of `prior` of {meth}`Application.fit <fempy.application.Application.fit>`, `prior_mean` of {class}`~fempy.application.Fit` |
| $\mathbf{L}$ | matrix of the prior | `L` of `prior` of {meth}`Application.fit <fempy.application.Application.fit>` |
| $\omega$ | singular value of the Jacobian with its columns multiplied by the parameters | `sv` of {class}`~fempy.application.Fit` |

## Verification

The derivatives are verified by the tests in
`fempy/tests/test_solvers.py`, `fempy/tests/test_physics.py`,
`fempy/tests/test_analysis.py`, `fempy/tests/test_history.py`,
`fempy/tests/test_scan.py`, `fempy/tests/test_application.py`,
`fempy/tests/test_study.py` and in the tests of the laws and the
methods. In these tests, the following properties are checked:

- The derivatives through Newton's method with respect to its arguments,
  to the prescribed values, also on tied nodes, and to the coordinates
  of the nodes agree with the finite differences of converged solutions,
  in the forward and in the reverse mode, with every solver, and so do
  the second derivatives. The tangent and the adjoint solves reuse the
  factorization of the solution, and a function which calls Newton's
  method under `jax.jit` raises an error. For an affine system solved in
  a single step, the rule takes the matrix of the solve instead of
  evaluating it, and the first and the second derivatives are those of
  the evaluated matrix.
- The derivatives through the runs of analyses agree with the finite
  differences: those of a plastic bar with respect to the yield stress,
  also of one group of elements, those of dynamic and axisymmetric runs
  with respect to the modulus, the absorbing boundaries and the
  coefficients of the Rayleigh damping, those of coupled and monolithic
  runs, and those of a fatigue damage through several cycles. A
  conduction with a closed form gives its derivative with respect to the
  conductivity, and the gradient with respect to a whole model gives the
  derivatives along its stiffness and loads.
- The stresses of the laws along whole strain paths have the same
  derivatives in the forward and in the reverse mode, which agree with
  the finite differences, and so do the derivatives of their tangents
  (second order).
- The compiled runs of steps give the derivatives of the eager steps, in
  both modes, and the batches of points give those of the points one by
  one, also with a geometric parameter. A point which does not converge,
  or which meets the failure criterion, is reported without derivatives,
  and the others are kept.
- The derivatives of the outputs of an application agree in the forward
  and the reverse mode to $10^{-10}$ and with the finite differences,
  for an output per step, at all the steps and per run, also in the unit
  coordinates of the parameters. An output which is not smooth is
  refused.
- The exact derivatives, given to a fit, reproduce its result, and
  approximate ones reach the parameters of noise-free data. The
  derivatives stored by a study equal those computed one by one.

## References

```{footbibliography}
```
