# Coupled fields

Many problems involve several fields which act on each other. A change
of the temperature, for example, causes a thermal strain of a solid, and
the resulting strain may in turn change the conductivity. In a saturated
soil, the pore pressure carries a part of the load. At the same time,
the strain of the skeleton changes the volume of the pores, which drives
the flow of the water. Other examples are the freezing of porous
materials and the gradient damage, in which the damage of a solid is
driven by a nonlocal strain solved as a separate field. In fempy, such
problems are described by {class}`~fempy.coupling.Coupled`. It joins the
physics models of several fields on one domain by the names of their
fields.

The fields act on each other in two ways. First, the laws and the
coefficients of one physics may depend on the other fields. They are
then written as an {class}`~fempy.materials.of`. Second, an *effect*
adds to one physics a term which depends on another field, e.g. the
thermal strain of a solid or the volume change of the skeleton in the
balance of the pore water. In what follows, the fields and their
dependencies are described first. Then the effects are presented, and
Biot's consolidation is given as an example. Next, the staggered scheme
is described, including the relaxation of its iterations and the
fixed-stress split. Finally, the monolithic scheme is presented. The
notation follows [Notation and conventions](../notation.md), and the
weak forms of the physics are given in [Weak form and
discretization](discretization.md) and in [Diffusion and
storage](../laws/diffusion.md#balance-equation).

## Fields and their dependencies

Let us consider the fields $\mathbf{u}_1, \dots, \mathbf{u}_N$ on one
domain $\Omega$, e.g. the temperature $T$, the displacement $\mathbf{u}$
and the pore pressure $p$. Each field is either solved by its physics
model or prescribed. A prescribed field is given by its nodal values, by
a number or by a function of the time, e.g. a measured temperature.
After the discretization described in [Weak form and
discretization](discretization.md#residual-and-tangent), each solved
field satisfies its own system of equations. This system depends on the
other fields, and it is written as follows:

$$
\mathbf{r}_i(\mathbf{u}_i; \, \mathbf{u}_j, \, j \ne i) = \mathbf{0}, \qquad i = 1, \dots, N,
$$ (cp-system)

where $\mathbf{r}_i$ is the residual of a step of the $i$-th physics. It
includes the terms of the rates discretized in time.

The dependence on the other fields arises at the Gauss points. A law, a
coefficient or an effect reads a *source* by its name. The sources are
the value of a field, e.g. "T", the gradient of a scalar field,
"T.grad", and the strain of a displacement, "u.strain". In addition, a
source may be an entry of the state of the law of another physics, e.g.
the ice saturation "T.ice" of a freezing soil or the plastic strain
"u.plastic_strain". Finally, "x" and "t" denote the position and the
time. For example, the law `of("T", lambda T: Elastic(isotropic(E(T),
nu)))` gives a solid whose modulus depends on the temperature. A law may
also read its own field, e.g. a conductivity $k(T)$ in the heat
equation. Its tangent then includes this dependence.

All the fields share one domain and one measure. However, the domain of
a field may be the linear domain of the others ({meth}`Domain.linear
<fempy.domain.Domain.linear>`), e.g. for a pressure which is linear in
the elements of a quadratic displacement. These are the elements of
Taylor and Hood{footcite:p}`taylor1973`, described in [Weak form and
discretization](discretization.md#elements).

The sources determine the order of the solution in a step. Let us say
that the field $i$ depends on the field $j$ if $\mathbf{r}_i$ reads
$\mathbf{u}_j$. If no fields depend on each other, the coupling is
*one-way*. For example, the temperature acts on the displacement through
the thermal strain, but not the other way. The fields are then solved
once in each step, in the order of their dependencies. Each of them
reads the values of the others at the end of the step, so that no error
of the coupling remains. Otherwise, some fields form a *cycle*, i.e.
they depend on each other through a chain of sources. The cycles are
found as the strongly connected components of the graph of the
dependencies. The fields of a cycle are solved together by one of the
two schemes described below. The fields ahead of the cycle are solved
once before it. In the monolithic scheme, the fields after the cycle are
solved once after it, while in the staggered scheme they are included in
its iterations.

For example, let us consider a consolidating soil which is heated. The
temperature acts on the displacement, and the pressure and the
displacement act on each other. In addition, let a species diffuse with
a diffusivity which depends on the strain. The units solved in turn are
then $T$, the cycle $(p, \mathbf{u})$ and the concentration $c$. They
are given by the attribute `units` of {class}`~fempy.coupling.Coupled`,
together with the order of the solution, `order`, and the presence of a
cycle, `cyclic`.

## Effects

An effect adds to one physics a term which depends on another field. It
names the field on which it acts and the fields which it reads. Its
parameters, e.g. the coefficient of the thermal expansion, are entries
of the {class}`~fempy.materials.Material` of each element group, next to
the laws. The values given to the effect itself are used for the groups
whose materials do not have them. The effects are given to
{class}`~fempy.coupling.Coupled`, or to a single model by
{meth}`Model.with_effects <fempy.model.Model.with_effects>`. The effects
on a solid modify its strain and its stress, and the effects on a
diffusion add terms to its content.

### Strains and stresses of a solid

Let $\hat{\boldsymbol{\sigma}}$ denote the stress given by the law of a
solid as a function of the strain and of the state. With the effects,
the stress at a Gauss point is given by:

$$
\boldsymbol{\sigma} = \hat{\boldsymbol{\sigma}}\Big(\boldsymbol{\varepsilon} - \sum_k \boldsymbol{\varepsilon}^*_k\Big) - b \sum_l \chi_l \, p_l \, \mathbf{I},
$$ (cp-stress)

where $\boldsymbol{\varepsilon}^*_k$ are the *eigenstrains*, i.e. the
strains of the free material. The last term is the stress of the pore
pressures $p_l$, with their weights $\chi_l$ and Biot's coefficient $b$.
Thus the law receives the strain without the eigenstrains, and a body
free to deform is not stressed by them. The pressures are positive in
compression, as described in [Notation and
conventions](../notation.md#strain-and-stress). It should be noted that
$p$ denotes here a pore pressure, and not the mean stress of Eq.
{eq}`eq-mean-stress`.

The thermal and the hygral strains are given by:

$$
\boldsymbol{\varepsilon}^*_T = \boldsymbol{\alpha} \, (T - T_0),
\qquad
\boldsymbol{\varepsilon}^*_w = \boldsymbol{\beta} \, (w - w_0),
$$ (cp-expansion)

where $\boldsymbol{\alpha}$ and $\boldsymbol{\beta}$ are the
coefficients of the linear expansion due to the temperature $T$ and the
moisture $w$. The values without the strain are $T_0$ and $w_0$. For an
isotropic material, the coefficients are numbers times the unit tensor.
They are added by {class}`~fempy.coupling.ThermalExpansion` and
{class}`~fempy.coupling.HygroExpansion`. The coefficients may also
depend on the temperature itself. They are then the mean coefficients
between $T_0$ and $T$, i.e. the secant ones. In plane strain, the strain
out of the plane is held. A plate heated by $\Delta T$ and free in its
plane then expands by $(1 + \nu) \, \alpha \, \Delta T$ in the plane,
and the stress $\sigma_{zz} = -E \, \alpha \, \Delta T$ keeps its
thickness.

The initial stress $\boldsymbol{\sigma}_0$ of a solid, e.g. that of the
ground before a construction, is also introduced as an eigenstrain. It
is given by $\boldsymbol{\varepsilon}^* = -\mathbb{C}^{-1} :
\boldsymbol{\sigma}_0$, where $\mathbb{C}$ is the elastic stiffness of
the law. For a plastic law, the stress is then given by:

$$
\boldsymbol{\sigma} = \boldsymbol{\sigma}_0 + \mathbb{C} : (\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_p),
$$ (cp-initial)

where the strain $\boldsymbol{\varepsilon}$ and the plastic strain
$\boldsymbol{\varepsilon}_p$ are measured from the initial state. A
yield condition is thus checked for the whole stress. The initial stress
is added by {class}`~fempy.coupling.InitialStress`, and the stress in
level ground is given by {func}`~fempy.geomechanics.geostatic`. The
stiffness is found in {class}`~fempy.materials.Elastic` and in the laws
made of it, e.g. {class}`~fempy.materials.Plastic` and
{class}`~fempy.materials.Damage`. The latter degrades the initial stress
as well, and a viscoelastic law relaxes it. A stress in equilibrium with
the loads at the start leaves the body at rest.

The stress of the pore pressures is added by
{class}`~fempy.coupling.EffectiveStress`. The law of the solid then
gives the effective stress $\boldsymbol{\sigma}'$, and Eq.
{eq}`cp-stress` gives the total stress, which is the result "stress". A
yield condition is thus checked for the effective stress. A single
pressure has the weight $\chi = 1$. Several pressures describe the pores
filled with more than one phase. For example, the weight $\chi(S_e)$ of
the effective saturation gives the effective stress of Bishop for an
unsaturated soil{footcite:p}`bishop1963`. Similarly, the pressures of
the liquid and of the ice, weighted by their saturations, give the
stress of a freezing soil, as described in
[Freezing](../laws/freezing.md#water-content-of-freezing-pores).
Together with an {class}`~fempy.coupling.InitialStress`, the initial
stress is the effective one.

### Content of a diffusion

The effects on a diffusion add terms to the content $m$ of Eq.
{eq}`df-balance`. Let $m_0$ denote the content of the physics itself. It
is either $C \phi$, with the capacity $C$ and the potential $\phi$, or
the content of a storage law. With the effects, the content is given by:

$$
m = m_0(\phi) + \sum_k m_k,
$$ (cp-content)

where the terms $m_k$ depend on the other fields, on the state of their
laws, on the position and on the time. The term $b \operatorname{tr}
\boldsymbol{\varepsilon}$ of {class}`~fempy.coupling.BiotStorage` is the
volume of the pores which the strain of the solid opens. Any other term
is given as a function by {class}`~fempy.coupling.Content`, e.g. the
thermal expansion of the pore water. The terms of freezing pores are
given by {class}`~fempy.freezing.FreezingStorage`, as described in
[Freezing](../laws/freezing.md#water-content-of-freezing-pores).

The rate of each term is computed from its values at the steps, as for a
storage law (see [Diffusion and
storage](../laws/diffusion.md#capacity-and-storage)). In a step of the
backward Euler method, the transient term of Eq. {eq}`df-content-step`
is thus $(m - m_n) / \Delta t$, where the terms $m_k$ are evaluated at
the end and at the start of the step. As a result, the content, e.g. the
volume of the water, is conserved exactly, also for the terms which are
nonlinear in the fields.

### Biot's consolidation

Let us consider a saturated porous medium with the displacement
$\mathbf{u}$ of the skeleton and the pore pressure $p$. The effective
stress of {class}`~fempy.coupling.EffectiveStress` and the term of
{class}`~fempy.coupling.BiotStorage` then give Biot's theory of
consolidation{footcite:p}`biot1941`. Its equations are the equilibrium
of the mixture and the balance of the pore fluid, given by:

$$
\nabla \cdot (\boldsymbol{\sigma}' - b \, p \, \mathbf{I}) + \rho \, \mathbf{g} = \mathbf{0},
\qquad
\frac{\partial}{\partial t} \left( b \operatorname{tr} \boldsymbol{\varepsilon} + S \, p \right) + \nabla \cdot \mathbf{q} = f,
$$ (cp-biot)

where $\rho \, \mathbf{g}$ is the weight per unit volume, $\mathbf{q}$
is the flux of Darcy's law {eq}`df-darcy` and $f$ is the source per unit
volume. The storage coefficient $S$, i.e. the inverse of Biot's modulus,
is due to the compressibility of the fluid and of the grains. In fempy,
$S$ is the `storage` of the material, i.e. the capacity of
{class}`~fempy.model.Flow`. The pressure is either the excess pressure,
which is zero at the start, or the total one. In the first case, the
hydrostatic pressure balances the buoyancy, and $\rho \, \mathbf{g}$ is
the buoyant weight. In the second case, it is the saturated weight, and
the weight of the water enters Darcy's law.

In one dimension, the equations reduce to Terzaghi's
theory{footcite:p}`terzaghi1943`. Let us consider a column of the height
$H$, which is held laterally and drained at its top. At $t = 0$, it is
loaded at the top by the pressure $P$. At the first instant, the fluid
has no time to flow, and the response is *undrained*. Next, the excess
pressure dissipates according to the equation $\partial p / \partial t =
c_v \, \partial^2 p / \partial z^2$, where $z$ is the coordinate along
the column. The initial pressure and the *coefficient of consolidation*
are given by:

$$
p_0 = \frac{b \, P}{b^2 + S \, M_{oed}},
\qquad
c_v = \frac{k}{S + b^2 / M_{oed}},
$$ (cp-terzaghi)

where $M_{oed} = \lambda + 2 \mu$ is the modulus of the compression in
one direction and $k$ is the conductivity of Darcy's law, i.e. the
permeability divided by the viscosity of the fluid. The settlement grows
from the undrained value $(P - b \, p_0) \, H / M_{oed}$ to the final
value $P \, H / M_{oed}$. For incompressible constituents, i.e. $S = 0$
and $b = 1$, the pressure $p_0 = P$ carries the whole load at first, and
$c_v = k \, M_{oed}$. Half of the consolidation then takes place at the
time $t = 0.197 \, H^2 / c_v$.

In the undrained limit, i.e. for a fluid of low compressibility with a
low permeability or with short steps, the pressure acts as a Lagrange
multiplier of the constraint on the volume. The problem then has the
structure of incompressible elasticity. With equal orders of
interpolation of the displacement and of the pressure, the pressure is
not stable, and the load computed on a coarse mesh is far from the
converged one. The elements of Taylor and Hood are therefore used, i.e.
a pressure on {meth}`Domain.linear <fempy.domain.Domain.linear>` with a
quadratic displacement.

The symbols of the effects correspond to fempy as follows:

| symbol | fempy | |
|---|---|---|
| $\boldsymbol{\alpha}$, $T_0$ | `alpha`, `T0`; `ThermalExpansion(u, T, T0)` | the coefficient of the thermal expansion (a number or a $3 \times 3$ tensor) and the temperature without the thermal strain |
| $\boldsymbol{\beta}$, $w_0$ | `beta`, `w0`; `HygroExpansion(u, w, w0)` | the coefficient of the hygral expansion and the moisture without the hygral strain |
| $\boldsymbol{\sigma}_0$, $\mathbb{C}$ | `sigma0`, `C`; `InitialStress(sigma0, u, C)` | the initial stress and the elastic stiffness (by default that of the solid law) |
| $b$, $p_l$, $\chi_l$ | `biot`; `EffectiveStress(u, p, biot)` | Biot's coefficient, the pressures and their weights (`p` a name, or a dict `{pressure: weight}`) |
| $b \operatorname{tr} \boldsymbol{\varepsilon}$ | `BiotStorage(p, u, biot, fixed_stress)` | the volume of the pores opened by the strain |
| $m_k$ | `Content(on, value)` | a term of the content, an {class}`~fempy.materials.of` |
| $S$ | `storage` | the storage coefficient, the capacity of {class}`~fempy.model.Flow` |

The names in the first column of fempy are the entries of the materials,
and the values given to the effects are their defaults.

## Staggered scheme

In the staggered scheme, which is the default, the fields of a cycle are
solved in turn, each with the last values of the others. Let the
superscript $k$ denote the iteration. One pass through the $n$ fields of
the cycle, called a *sweep*, is given by:

$$
\mathbf{r}_i\big(\mathbf{u}_i^{k+1}; \, \mathbf{u}_j^{k+1}, \, j < i; \, \mathbf{u}_j^{k}, \, j > i\big) = \mathbf{0}, \qquad i = 1, \dots, n.
$$ (cp-sweep)

Each field is thus solved by its own model, with its own integrator and
solver, e.g. BDF for the pressure and Static for the displacement. Each
solution is a step from $t_n$ to $t_{n+1}$ with the state of the law at
$t_n$. The sweeps are repeated until no field changes by more than the
tolerance `tol` relative to its magnitude, i.e. until:

$$
\max_i \frac{\| \mathbf{u}_i^{k+1} - \mathbf{u}_i^{k} \|_\infty}{\| \mathbf{u}_i^{k+1} \|_\infty} \le \text{tol},
$$ (cp-change)

where $\| \cdot \|_\infty$ is the largest absolute value of the nodal
values. Two kinds of changes are not counted. First, if the values of a
field at the start of its solution already pass the test of Newton's
method, its change is below the accuracy of the solution. Second, a
change at the level of round-off of the largest magnitude of the field
over the steps is ignored. The latter occurs, for example, when the
pressure has dissipated, so that its own values are round-off. If the
sweeps do not converge within `maxiter` iterations, the step is cut in
half and repeated.

The solutions of the staggered scheme are small, and each field may use
its own integrator. The scheme thus suits a weak coupling, e.g. the
thermal expansion with a conductivity which depends weakly on the
strain. For a strong coupling, however, it converges slowly or not at
all. For example, a softening solid with gradient damage would need
thousands of sweeps past the peak of the load. Moreover, the derivatives
by JAX do not pass through the sweeps, since their test of convergence
and their relaxation need concrete values. The monolithic scheme is used
in these cases.

### Relaxation

The sweeps are accelerated by the relaxation of Aitken, given by
`relax="aitken"`. Let $\mathbf{y}^k$ collect the values of all the
fields of the cycle, each scaled by its largest absolute value, and let
$\tilde{\mathbf{y}}^{k+1}$ denote the result of the sweep. The relaxed
values are $\mathbf{y}^{k+1} = \mathbf{y}^k + \omega_k \, \mathbf{h}_k$,
where $\mathbf{h}_k = \tilde{\mathbf{y}}^{k+1} - \mathbf{y}^k$. The
factor $\omega_k$ is found from the last two changes as
follows{footcite:p}`irons1969,kuttler2008`:

$$
\omega_k = -\omega_{k-1} \, \frac{\mathbf{h}_{k-1} \cdot (\mathbf{h}_k - \mathbf{h}_{k-1})}{\| \mathbf{h}_k - \mathbf{h}_{k-1} \|^2},
$$ (cp-aitken)

with $\omega_0 = 1$. In fempy, the factor is limited to the range $[-2,
2]$. The relaxation saves sweeps where they converge slowly, e.g. in
softening or plastic solids. It also makes the fixed-stress split
described below less sensitive to its parameter.

### Fixed-stress split

In Biot's consolidation, the pressure and the displacement are strongly
coupled if the fluid is stiff, i.e. if the storage $S$ is small compared
to $b^2 / M_{oed}$. A plain staggered scheme then fails, since each
solution overshoots. If the flow is solved first at a fixed strain, the
sweeps converge only for a weak coupling{footcite:p}`kim2011`. The
*fixed-stress split* of Kim et al. adds instead the following term to
the content of the flow:

$$
m_{fs} = L \, (p - p^k),
$$ (cp-fixed-stress)

where $p^k$ is the pressure of the previous iteration. The term vanishes
at convergence, so that the solution is not changed. Its parameter is
given by default by:

$$
L = \frac{b^2}{K_d}, \qquad K_d = \lambda + \frac{2 \mu}{d},
$$ (cp-beta)

where $K_d$ is the drained bulk modulus and $d$ is the dimension of the
domain. The reasoning for this value is as follows. Let the mean total
stress $K_d \operatorname{tr} \boldsymbol{\varepsilon} - b \, p$ be held
fixed while the pressure changes by $\Delta p$. The volumetric strain
then changes by $b \, \Delta p / K_d$, and the term $b \operatorname{tr}
\boldsymbol{\varepsilon}$ of the content by $(b^2 / K_d) \, \Delta p$.
Thus the term $m_{fs}$ anticipates the volume change of the pores, which
the solution of the displacement then gives. The split is given by
`BiotStorage(fixed_stress=True)`, and the modulus is the entry `K` of
the material or that of its elastic law. The parameter $L$ may also be
given directly. In the sweeps, the pressure is solved first.

Mikelić and Wheeler proved that the iterations converge for $L \ge b^2 /
(2 K_d)${footcite:p}`mikelic2013`, and Both et al. confirmed it for
heterogeneous media{footcite:p}`both2017`. The best parameter lies
between $b^2 / (2 K_d)$ and $b^2 / K_d$, and it depends also on the
permeability, the storage and the length of the
step{footcite:p}`storvik2019`. For a column compressed in one direction,
$d = 1$ should be taken, which gives $L = b^2 / (\lambda + 2 \mu)$. In
the column of the example of {class}`~fempy.coupling.Coupled`, this
value needs about three times fewer sweeps than that of $d = 2$. A
yielding solid is softer, and the iterations become slow. A larger
parameter or the relaxation then helps. The monolithic scheme does not
need the split, and it ignores it.

## Monolithic scheme

In the monolithic scheme, given by `scheme="monolithic"`, the fields of
a cycle are solved as one system by Newton's method. The residuals and
the unknowns of the fields are stacked, and the tangent of the block is
given by:

$$
\mathbf{R} = \begin{bmatrix} \mathbf{r}_1 \\ \vdots \\ \mathbf{r}_n \end{bmatrix},
\qquad
\mathbf{K}_{ij} = \frac{\partial \mathbf{r}_i}{\partial \mathbf{u}_j}, \quad i, j = 1, \dots, n.
$$ (cp-block)

The diagonal blocks are the tangents of the physics, given by Eq.
{eq}`wf-tangent`. The coupling blocks $\mathbf{K}_{ij}$, $i \ne j$, are
obtained by automatic differentiation of the integrand of the $i$-th
physics with respect to the inputs which it reads from $\mathbf{u}_j$,
i.e. the values, the gradients or the strains. They also include the
derivatives of the loads whose {class}`~fempy.materials.of` reads the
field. The derivatives of the content terms are multiplied by the
coefficient of the rate in the integrator, e.g. $1 / \Delta t$ in the
backward Euler method. For Biot's consolidation with this method, the
block has the structure known from the finite element analysis of
consolidation{footcite:p}`lewis1998`:

$$
\begin{bmatrix}
\mathbf{K} & -\mathbf{Q} \\
\mathbf{Q}^T / \Delta t & \mathbf{D} + \mathbf{S} / \Delta t
\end{bmatrix},
\qquad
Q_{ai,c} = \int_\Omega b \, \frac{\partial N_a}{\partial x_i} \, N_c \, dV,
$$ (cp-biot-block)

where $\mathbf{K}$ is the tangent of the solid, $\mathbf{D}$ is the
matrix of the flux of Darcy's law, and $\mathbf{S}$ is the capacity
matrix {eq}`df-capacity` of the storage coefficient. Here $N_a$ is the
shape function of the node $a$ of the displacement, and $N_c$ that of
the node $c$ of the pressure.

The tangent of the block is exact. Newton's method thus converges
quadratically, also for a strong coupling. For example, the bar with
gradient damage converges past the peak of the load, where the staggered
sweeps would need thousands of iterations. A linear block, e.g. Biot's
consolidation of an elastic solid, is solved in one iteration. An
exception are the state entries of other physics in the block, e.g. the
ice saturation "T.ice" read by the flow. They are taken from the update
of the state at the current iterate, without their derivatives. In this
coupling, Newton's method converges only linearly, and it may fail if
the coupling is strong. It should be noted that a strain read as
"u.strain" is differentiated, unlike a strain stored in the state of the
law.

With one mesh, the block is one vector field with the components of all
its fields at each node, e.g. three components for $\mathbf{u}$ and $p$
in two dimensions. A field on the linear domain has no unknowns at the
midside nodes. These are fixed in the block, and the values of the field
there are interpolated afterwards. The fields of a block share one
integrator, i.e. BDF of one order for the transient fields. The static
fields have the same equations under it. So far, the integrators of
dynamics and constraints other than
{class}`~fempy.constraints.Dirichlet` are not available in a block.

The derivatives by JAX pass exactly through the monolithic steps, as
well as through the steps of a one-way coupling. Thus the derivatives of
a coupled analysis with respect to the parameters of its materials,
effects and boundary conditions are obtained through its whole history,
e.g. through a freezing soil with its ice content, the pressure of the
liquid and the deformation of the skeleton. The monolithic scheme is
therefore preferred for a strong coupling, for softening and for
derivatives. The staggered scheme suits a weak coupling and the fields
which need different integrators.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\mathbf{u}_i$, $\mathbf{u}_i^k$ | nodal values of the $i$-th field, and those of the iteration $k$ | `fields` of {class}`~fempy.coupling.Coupled` |
| $N$ | number of the fields | |
| $T$ | temperature | field `T` of {class}`~fempy.model.Heat` |
| $p$ | pore pressure, positive in compression | field `p` of {class}`~fempy.model.Flow` |
| $\mathbf{r}_i$ | residual of a step of the $i$-th physics, Eq. {eq}`cp-system` | {func}`~fempy.assembly.residual` |
| $k$ | conductivity, e.g. of the heat, or of Darcy's law as the permeability divided by the viscosity | `k` of {class}`~fempy.materials.Fourier`, `K` and `mu` of {class}`~fempy.materials.Darcy` |
| $c$ | concentration | field `c` of {class}`~fempy.model.Diffusion` |
| $\hat{\boldsymbol{\sigma}}$ | stress given by the law of a solid | |
| $\boldsymbol{\varepsilon}^*_k$ | eigenstrains | effects of {mod}`fempy.coupling` |
| $p_l$, $\chi_l$ | pore pressures and their weights, Eq. {eq}`cp-stress`, e.g. Bishop's weight $\chi(S_e)$ | `p` of {class}`~fempy.coupling.EffectiveStress` |
| $\boldsymbol{\varepsilon}^*_T$, $\boldsymbol{\varepsilon}^*_w$ | thermal and hygral strains, Eq. {eq}`cp-expansion` | {class}`~fempy.coupling.ThermalExpansion`, {class}`~fempy.coupling.HygroExpansion` |
| $\boldsymbol{\alpha}$, $\alpha$ | coefficient of the thermal expansion, a tensor or a number | entry `alpha` of the material |
| $\boldsymbol{\beta}$ | coefficient of the hygral expansion | entry `beta` of the material |
| $w$ | moisture | `w` of {class}`~fempy.coupling.HygroExpansion` |
| $T_0$, $w_0$ | temperature and moisture without the strain | entries `T0`, `w0` of the material |
| $\boldsymbol{\sigma}_0$ | initial stress | `sigma0` of {class}`~fempy.coupling.InitialStress` |
| $\boldsymbol{\varepsilon}_p$ | plastic strain | state `"plastic_strain"` of {class}`~fempy.materials.Plastic` |
| $S_e$ | effective saturation | state `"saturation"` of {class}`~fempy.materials.VanGenuchten` |
| $m$ | content, i.e. the stored quantity per unit volume | result `"content"` |
| $m_0$ | content of a diffusion without the effects | |
| $C$ | capacity per unit volume | entries `rho` and `c`, `storage` or `capacity` of the material |
| $\phi$ | potential of a diffusion | `phi` of {class}`~fempy.materials.Diffusive` |
| $m_k$ | terms of the content added by the effects, Eq. {eq}`cp-content` | {class}`~fempy.coupling.Content`, {class}`~fempy.coupling.BiotStorage` |
| $\rho$, $\mathbf{g}$ | density, gravitational acceleration | entry `rho` of the material, `g` of {class}`~fempy.model.Gravity` |
| $\mathbf{q}$ | flux of Darcy's law | result `"flux"` |
| $f$ | source per unit volume | `f` of {class}`~fempy.model.Load` |
| $S$ | storage coefficient, the inverse of Biot's modulus | entry `storage` of the material |
| $H$ | height of a column | |
| $P$ | pressure on the top of a column | |
| $z$ | coordinate along a column | |
| $c_v$ | coefficient of consolidation, Eq. {eq}`cp-terzaghi` | |
| $p_0$ | undrained pressure at the start, Eq. {eq}`cp-terzaghi` | |
| $M_{oed}$ | oedometric modulus, $\lambda + 2 \mu$ | |
| $n$ | number of the fields of a cycle | |
| $\text{tol}$ | tolerance of the sweeps, Eq. {eq}`cp-change` | `tol` of {class}`~fempy.coupling.Coupled` |
| $\lVert \cdot \rVert_\infty$ | largest absolute value of the nodal values | |
| $\mathbf{y}^k$, $\tilde{\mathbf{y}}^{k+1}$ | scaled values of the fields of a cycle, and the result of a sweep | |
| $\mathbf{h}_k$ | change of the scaled values in a sweep | |
| $\omega_k$ | factor of the relaxation of Aitken, Eq. {eq}`cp-aitken` | `relax="aitken"` of {class}`~fempy.coupling.Coupled` |
| $m_{fs}$ | term of the fixed-stress split, Eq. {eq}`cp-fixed-stress` | `fixed_stress` of {class}`~fempy.coupling.BiotStorage` |
| $L$ | parameter of the fixed-stress split, Eq. {eq}`cp-beta` | `fixed_stress` of {class}`~fempy.coupling.BiotStorage` |
| $K_d$ | drained bulk modulus in $d$ dimensions | entry `K` of the material, {func}`~fempy.materials.bulk_modulus` |
| $d$ | dimension of the domain | `d` of {func}`~fempy.materials.bulk_modulus` |
| $\mathbf{R}$, $\mathbf{K}_{ij}$ | stacked residuals and blocks of the tangent of a cycle, Eq. {eq}`cp-block` | |
| $\mathbf{K}$ | tangent of the solid | {func}`~fempy.assembly.tangent` |
| $\mathbf{Q}$ | coupling matrix of the pressure and the displacement, Eq. {eq}`cp-biot-block` | |
| $N_a$, $N_c$ | shape functions of the nodes $a$ of the displacement and $c$ of the pressure | |
| $\mathbf{D}$ | matrix of the flux of Darcy's law | |
| $\mathbf{S}$ | capacity matrix of the storage coefficient, Eq. {eq}`df-capacity` | |

## Verification

The coupling is verified by the tests in `fempy/tests/test_coupling.py`,
`fempy/tests/test_poro.py`, `fempy/tests/test_consolidation.py`,
`fempy/tests/test_monolithic.py`,
`fempy/tests/test_application_coupled.py` and
`fempy/tests/test_taylor_hood.py`. The following problems are
considered:

- A plate in plane strain, heated uniformly and free in its plane,
  expands by $(1 + \nu) \, \alpha \, \Delta T$ without stress in the
  plane, and $\sigma_{zz} = -E \, \alpha \, \Delta T$. A fully
  restrained block has the stress $-3 K \alpha \, \Delta T \,
  \mathbf{I}$. A linear temperature gives a compatible thermal strain,
  so that a plate on point supports has no stress in its plane. The
  swelling by moisture gives the same stresses as the thermal strain.
- A transient temperature integrated by BDF of the second order acts on
  a static solid. The coupled analysis gives the same results as the two
  models solved in turn by hand.
- A solid reads the temperature through its thermal strain, and the
  conductivity depends on the volumetric strain. The fields iterated in
  a cycle are shown to satisfy both physics, within a relative
  difference of $10^{-9}$ from the solution of each physics with the
  other field fixed.
- The temperature, the cycle of the pressure and the displacement, and a
  diffusion which reads the strain are solved as three units. The
  monolithic and the staggered schemes give the same fields.
- The pressure and the settlement of Terzaghi's column are compared with
  the series solution, within $3 \cdot 10^{-3}$ of the load. The
  monolithic scheme gives the same fields as the fixed-stress split, and
  a linear step takes one iteration of Newton's method.
- For incompressible constituents, the plain staggered scheme does not
  converge, while the fixed-stress split does. Moreover, a step whose
  sweeps diverge is cut, and the sizes of the fields of the diverged
  sweeps are not used in the test of round-off.
- A block held on all sides has the total stress $-b \, p \,
  \mathbf{I}$. The stress of the pressures of the liquid and the ice,
  weighted by the ice saturation, is checked. In addition, an
  unsaturated column at the hydrostatic equilibrium is stressed by $-S_e
  \, p \, \mathbf{I}$, with Bishop's weight $\chi = S_e$ read from the
  state "p.saturation" of the flow.
- A triaxial sample of a plastic soil is consolidated and then sheared.
  Undrained, its mean effective stress stays constant and the deviator
  reaches the undrained strength. Drained, the deviator reaches the
  drained strength. Both strengths are given in closed form. A run saved
  after the dissipation of the pressure and loaded again continues as
  the run without the interruption.
- A bar with gradient damage, solved by the monolithic scheme, is loaded
  past the peak. The forces on meshes of 20 and 40 elements agree within
  1%.
- The derivatives of the displacement with respect to the film
  coefficient of the convection and to the coefficient of the thermal
  expansion through a coupled analysis are compared with central
  differences. The derivative of the settlement of a consolidating
  column with respect to the permeability, through two monolithic steps,
  agrees with finite differences within $10^{-6}$. For a freezing soil
  with the pressure of the liquid and the deformation, the derivatives
  in the forward and the reverse modes agree with finite differences.
  The derivatives through the staggered iterations are refused.
- A footing on an undrained soil converges on a coarse mesh with the
  elements of Taylor and Hood, but not with equal orders of
  interpolation.

The undrained cooling of a freezing soil, solved by both schemes, is
described in [Freezing](../laws/freezing.md#verification). In addition,
the verification study of a [footing on consolidating
clay](../verification.md#footing-on-consolidating-clay) computes the
bearing capacity of a strip footing on clay at different rates of
loading. The capacity rises from the undrained one at fast loading to
the drained one at slow loading, and both limits are compared with
references computed on the same mesh.

## References

```{footbibliography}
```
