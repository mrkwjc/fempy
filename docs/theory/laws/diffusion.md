# Diffusion and storage

Many physical processes consist in the transport of a scalar quantity
down the gradient of its potential. Examples are the conduction of heat,
the flow of a fluid in a porous medium and the diffusion of a chemical
species or of moisture. These processes are described in fempy by
diffusion laws. A diffusion law gives the flux of the transported
quantity. The amount of this quantity stored in the material, called the
*content*, enters the balance through its rate. The built-in laws are
the linear laws of Fourier, Darcy and Fick, i.e.
{class}`~fempy.materials.Fourier`, {class}`~fempy.materials.Darcy` and
{class}`~fempy.materials.Fick`, and the law of unsaturated flow
{class}`~fempy.materials.VanGenuchten`, whose content is a nonlinear
function of the pore pressure. In what follows, the balance equation
shared by all the laws is given first, together with its boundary
conditions and its weak form. Then the linear laws are presented. Next,
the two forms of the transient term are discussed, i.e. a capacity and
the content of a storage law. Finally, the unsaturated flow is
described. The notation follows [Notation and
conventions](../notation.md).

## Balance equation

Let $\phi$ denote the potential. It is the temperature $T$ of
{class}`~fempy.model.Heat`, the pore pressure $p$ of
{class}`~fempy.model.Flow` or the concentration $c$ of
{class}`~fempy.model.Diffusion`. The content $m$ per unit volume, e.g.
the enthalpy, the water content or the amount of the species, changes
due to the flux $\mathbf{q}$ and the source $f$ per unit volume. This is
expressed by the balance equation:

$$
\dot{m} + \nabla \cdot \mathbf{q} = f \quad \text{in } \Omega.
$$ (df-balance)

The flux is given by the law as a function of the gradient and of the
potential, i.e. $\mathbf{q}(\nabla\phi, \phi)$. For example,
$\mathbf{q} = -\mathbf{k} \, \nabla\phi$, with the conductivity
$\mathbf{k}$, in the linear laws described below. The content is either
linear in the potential, with the rate $\dot{m} = C \dot{\phi}$ given by
the capacity $C$ per unit volume (e.g. the heat capacity $\rho c_p$, the
product of the density and the specific heat), or it is given by a
storage law (see [](#capacity-and-storage)). Without either of them, the
balance equation describes the steady state, $\nabla \cdot \mathbf{q} =
f$.

On the boundary $\partial\Omega$, with the outward normal $\mathbf{n}$,
either the potential is prescribed or the outflow $\mathbf{q} \cdot
\mathbf{n}$ is given by one of the following conditions:

$$
\phi = \bar{\phi}, \qquad
\mathbf{q} \cdot \mathbf{n} = -\bar{q}, \qquad
\mathbf{q} \cdot \mathbf{n} = h \, (\phi - \phi_\infty), \qquad
\mathbf{q} \cdot \mathbf{n} = \epsilon \, \sigma_{SB} \left[
(\phi + T_0)^4 - (\phi_{sky} + T_0)^4 \right].
$$ (df-boundary)

These are, in turn, a prescribed value (a
{class}`~fempy.constraints.Dirichlet` constraint), a prescribed flux
$\bar{q}$ into the body (a {class}`~fempy.model.Load` on the boundary),
the convection to an ambient value $\phi_\infty$ with the film
coefficient $h$ ({class}`~fempy.model.Convection`), and the radiation of
a surface with the emissivity $\epsilon$ to surroundings at the
temperature $\phi_{sky}$ ({class}`~fempy.model.Radiation`). In the last
condition, $\sigma_{SB}$ is the Stefan-Boltzmann constant and $T_0$ is
the absolute temperature of the zero of the scale of $\phi$, i.e. 273.15
K for degrees Celsius and zero for kelvins. Where nothing is prescribed,
the outflow vanishes, i.e. the boundary is insulated or impermeable.

Let $\Gamma_q$, $\Gamma_h$ and $\Gamma_r$ denote the parts of the
boundary with the last three conditions. The balance {eq}`df-balance` is
multiplied by a test function $v$, which vanishes where $\phi$ is
prescribed, and integrated by parts. This gives the weak
form{footcite:p}`lewis2004`:

$$
\begin{aligned}
&\int_\Omega \dot{m} \, v \, dV
- \int_\Omega \mathbf{q} \cdot \nabla v \, dV
+ \int_{\Gamma_h} h \, \phi \, v \, dA
+ \int_{\Gamma_r} \epsilon \, \sigma_{SB} \, (\phi + T_0)^4 \, v \, dA
\\
&\qquad = \int_\Omega f \, v \, dV
+ \int_{\Gamma_q} \bar{q} \, v \, dA
+ \int_{\Gamma_h} h \, \phi_\infty \, v \, dA
+ \int_{\Gamma_r} \epsilon \, \sigma_{SB} \, (\phi_{sky} + T_0)^4
\, v \, dA.
\end{aligned}
$$ (df-weak)

The terms on the left-hand side enter the residual of a model and its
tangent, which are assembled as described in [Weak form and
discretization](../methods/discretization.md#residual-and-tangent). The
terms on the right-hand side are the external loads, which may vary in
time through their amplitudes ({func}`~fempy.model.amplitude`). The term
of the flux is given by the law ({class}`~fempy.materials.Diffusive`),
and the term of the content is described in [](#capacity-and-storage).
The convection term is linear in $\phi$, so that its matrix is constant.
The radiation term, however, is nonlinear. Its tangent, $4 \epsilon \,
\sigma_{SB} \, (\phi + T_0)^3$, is obtained by automatic
differentiation, and a model with radiation is solved by Newton's
iterations. In addition, the source may depend on the potential itself.
The term $\int_\Omega \kappa \, (\phi - \phi_r) \, v \, dV$ of
{class}`~fempy.model.Reaction`, added to the left-hand side, is a sink
with the coefficient $\kappa$, proportional to the excess of $\phi$ over
the value $\phi_r$, and it drives the field towards this value. Like the
convection term, it is linear. It gives, for example, the equation of
the nonlocal equivalent strain in gradient damage (see [Damage and
fatigue](damage.md#gradient-damage)).

The flux and the gradient are 3-vectors, also on a two-dimensional
domain, where $\partial\phi / \partial z = 0$. In axisymmetry they
consist of the radial, the axial and the hoop components, in this order.
The potential does not vary along the hoop direction, and the integrals
are taken over the full circle. The three physics take their laws and
their capacities from the materials of their element groups, as follows:

| physics | potential | law | capacity $C$ |
|---|---|---|---|
| {class}`~fempy.model.Heat` | the temperature `T` | `heat=`: {class}`~fempy.materials.Fourier` | `rho * c` |
| {class}`~fempy.model.Flow` | the pore pressure `p` | `flow=`: {class}`~fempy.materials.Darcy`, {class}`~fempy.materials.VanGenuchten` | `storage` |
| {class}`~fempy.model.Diffusion` | the concentration `c` | `diffusion=`: {class}`~fempy.materials.Fick` | `capacity` |

The other symbols correspond to the results and the arguments as
follows:

| symbol | fempy | |
|---|---|---|
| $\mathbf{q}$, $\nabla\phi$, $m$ | results `"flux"`, `"gradient"`, `"content"` | at the Gauss points |
| $f$ | `Load(d, f)` | the source per volume, on the model's domain `d` |
| $\bar{q}$ | `Load(where, q)` | the flux into the body per area, on a boundary |
| $h$, $\phi_\infty$ | `Convection(where, h, T_inf)` | the film coefficient and the ambient value |
| $\epsilon$, $\phi_{sky}$, $T_0$, $\sigma_{SB}$ | `Radiation(where, emissivity, T_sky, offset, sigma)` | the radiation of a surface |
| $\kappa$, $\phi_r$ | `Reaction(coef, value)` | the reaction in the volume |

## Linear laws

Fourier's law of heat conduction, {class}`~fempy.materials.Fourier`, and
Fick's law of diffusion, {class}`~fempy.materials.Fick`, have the same
form:

$$
\mathbf{q} = -\mathbf{k} \, \nabla T, \qquad
\mathbf{q} = -\mathbf{D} \, \nabla c,
$$ (df-fourier)

where $\mathbf{k}$ is the conductivity and $\mathbf{D}$ is the
diffusivity{footcite:p}`crank1975`. These are symmetric
positive-definite second-order tensors, or numbers for isotropic
materials, i.e. $\mathbf{k} = k \, \mathbf{I}$. An anisotropic tensor,
e.g. of a layered or a fibrous material, is given in the material axes
as $\operatorname{diag}(k_1, k_2, k_3)$. In the axes of the body it is
then $\mathbf{Q} \mathbf{k} \mathbf{Q}^T$, where the columns of the
rotation $\mathbf{Q}$ ({func}`~fempy.materials.rotation`) are the
material axes. On a two-dimensional domain the tensor may also be given
as a $2 \times 2$ tensor in the plane.

Darcy's law of flow in a porous medium, {class}`~fempy.materials.Darcy`,
also takes into account the weight of the fluid:

$$
\mathbf{q} = -\frac{\mathbf{K}}{\mu} \left( \nabla p
- \rho_f \mathbf{g} \right),
$$ (df-darcy)

where $\mathbf{K}$ is the permeability, $\mu$ is the viscosity of the
fluid and $\rho_f \mathbf{g}$ is its weight per unit volume, i.e. a
vector along the gravity{footcite:p}`bear1972`. The fluid is at rest
under the hydrostatic pressure, $\nabla p = \rho_f \mathbf{g}$, which
grows with the depth. With $\mu = 1$, the tensor $\mathbf{K}$ is the
conductivity of the pressure, $\mathbf{K} / \mu$. In the units of the
pressure head, the weight is the unit vector along the gravity, e.g.
$(0, -1)$ with $y$ pointing up, and $\mathbf{K}$ is the hydraulic
conductivity. Equation {eq}`df-darcy` then gives the flux $-\mathbf{K}
\, \nabla (p + y)$, where $p + y$ is the hydraulic head.

The flux of the three laws is linear in the gradient and independent of
the potential, and the laws have no state. Therefore they are of the
linearity "constant" (see {mod}`fempy.linearity`), as is the elastic
law. A steady model with these laws is solved by a single linear solve.
The same holds for a step of a transient model with a constant capacity.
Its matrix, e.g. the tangent plus the capacity matrix divided by $\Delta
t$ in the backward Euler method, is assembled and factorized once, as
long as the length of the step stays the same. This property is
preserved by the convection and the reaction, but not by the radiation.

A conductivity that depends on the potential itself, e.g. $k(T)$, on the
fields of other physics or on the position is given by an
{class}`~fempy.materials.of`, e.g. `of("T", lambda T: Fourier(k(T)))`,
or by a subclass of {class}`~fempy.materials.Diffusive`. Such a law is
nonlinear, and its tangent is obtained by automatic differentiation.
Like any parameter of a law, the conductivities may be traced by JAX.
Thus the derivatives of a solution with respect to them are obtained
through the solution. The symbols correspond to the arguments of the
laws as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbf{k}$ | `k` of {class}`~fempy.materials.Fourier` | the conductivity: a number, a $3 \times 3$ or $2 \times 2$ tensor, or a field of them |
| $\mathbf{D}$ | `D` of {class}`~fempy.materials.Fick` | the diffusivity, of the same forms |
| $\mathbf{K}$, $\mu$ | `K`, `mu` of {class}`~fempy.materials.Darcy` | the permeability, of the same forms, and the viscosity (by default 1) |
| $\rho_f \mathbf{g}$ | `weight` | the weight of the fluid per volume, a vector (by default none) |

## Capacity and storage

The transient term $\dot{m}$ in Eq. {eq}`df-balance` takes one of two
forms. With a capacity $C$, the content is linear in the potential. The
term $\int_\Omega C \, \dot{\phi} \, v \, dV$ then gives, with the shape
functions $N_a$ of the nodes, the capacity matrix:

$$
M_{ab} = \int_\Omega C \, N_a \, N_b \, dV,
$$ (df-capacity)

which is the coefficient of the rates of the nodal values
({meth}`~fempy.model.Model.damping`). The capacity is a parameter of the
material, or a product of two parameters, e.g. $\rho \, c_p$ for the
heat. It may vary in space or depend on the fields of other physics, but
not on its own potential. A model whose capacity depends on its own
field is treated as an error. The reasoning for this restriction is as
follows. A capacity that varies with the potential is the derivative of
the content, $C = dm / d\phi$. Its rate discretized in time, e.g. $C \,
(\phi - \phi_n) / \Delta t$, is not equal to the change of the content
$(m - m_n) / \Delta t$ unless $C$ is constant over the step. The balance
would then be violated, and the more so where the capacity changes
sharply, e.g. at a phase change or at the onset of saturation of a soil.
This was shown by Celia et al.{footcite:p}`celia1990` for the
unsaturated flow. Such a material is therefore described by a storage
law instead.

A storage law gives the content itself, $m(\phi, \text{state})$, with
internal variables of its own, e.g. the saturation or the ice
saturation, the latter also with hysteresis. The rate of the content is
then computed from its values at the steps, and the time integration is
applied to $m$ directly. A step of the backward Euler method solves the
following equation:

$$
\frac{1}{\Delta t} \int_\Omega (m - m_n) \, N_a \, dV
- \int_\Omega \mathbf{q} \cdot \nabla N_a \, dV = F_a
$$ (df-content-step)

at each node $a$, where $F_a$ denotes the other terms of Eq.
{eq}`df-weak`, i.e. the sources and the boundary terms. Since the shape
functions sum to one, $\sum_a \nabla N_a = \mathbf{0}$. Thus the term of
the flux vanishes when the equations are summed over all the nodes. For
a body whose boundary has only prescribed fluxes, this sum gives:

$$
\int_\Omega m \, dV - \int_\Omega m_n \, dV
= \Delta t \left( \int_\Omega f \, dV
+ \int_{\partial\Omega} \bar{q} \, dA \right).
$$ (df-conservation)

This means that the content changes exactly by its inflow over the step,
for any length of the step and for any nonlinearity of $m$. In
particular, a closed body keeps its content to round-off. In general,
the inflow also includes the flows due to the convection, the radiation
and the reaction, and those through the nodes with prescribed values.
This is the mass-conservative scheme of Celia et
al.{footcite:p}`celia1990`, which fempy applies to any storage law. The
second-order formula of {class}`~fempy.analysis.BDF` combines the
contents of the last steps in the same way as it combines the
potentials. Therefore it also keeps the content of a closed body.

The tangent of the content term is the capacity of the step, $\partial m
/ \partial \phi$, which is obtained by automatic differentiation. The
flux of a storage law uses the state that the content returns at the new
potential, e.g. the permeability at the new saturation. Thus the flux
and the content are consistent within the step. The content of a storage
law replaces the capacity of its material, e.g. $\rho \, c_p$, in the
element groups of the law, while the other groups keep their capacities.
A storage law is always solved by Newton's iterations, whatever its
flux. The line search is turned on by default, since the content may
change sharply with the potential. An analysis integrates a model with a
capacity or a storage law by {class}`~fempy.analysis.BDF` of the first
order by default. Other models are integrated by
{class}`~fempy.analysis.Static`, which ignores the content and gives the
steady state.

## Unsaturated flow

{class}`~fempy.materials.VanGenuchten` describes the flow of water in a
porous medium that is partly filled with air, i.e. the equation of
Richards{footcite:p}`richards1931`. This is the balance equation
{eq}`df-balance` of the water content $\theta$ per unit volume, in which
the flux of Darcy's law is reduced by the relative permeability $k_r$:

$$
\dot{\theta} - \nabla \cdot \left[ k_r \, \frac{\mathbf{K}}{\mu}
\left( \nabla p - \rho_f \mathbf{g} \right) \right] = 0.
$$ (df-richards)

The pore pressure $p$ is positive in compression (see [Notation and
conventions](../notation.md#strain-and-stress)). Thus a negative
pressure is a suction, $s = \max(-p, 0)$. The water content follows the
retention curve of van Genuchten{footcite:p}`vangenuchten1980`:

$$
\theta = \theta_r + (\theta_s - \theta_r) \, S_e + S \, p, \qquad
S_e = \left[ 1 + (\alpha s)^n \right]^{1/n - 1},
$$ (df-retention)

where $\alpha$ and $n > 1$ are the parameters of the curve, $S_e$ is the
effective saturation and $S$ is the specific storage, due to the
compressibility of the water and the skeleton. The effective saturation
falls from one at $s = 0$ to zero at large suctions, so that the content
falls from the saturated value $\theta_s$ to the residual value
$\theta_r$. The relative permeability is that of
Mualem{footcite:p}`mualem1976`, in the closed form of van Genuchten:

$$
k_r = \sqrt{S_e} \left[ 1 - \left( 1 - S_e^{n / (n - 1)}
\right)^{1 - 1/n} \right]^2.
$$ (df-mualem)

Where $p \ge 0$, the medium is saturated, $S_e = 1$ and $k_r = 1$. The
law then reduces to Darcy's law with the storage coefficient $S$. Thus a
single law covers the zones both below and above a water table. The
parameter $\alpha$ is expressed in the inverse units of $p$, i.e. in 1/m
for pressure heads and in 1/Pa for pressures. With the pressure heads,
the weight and the hydraulic conductivity are defined as in the linear
Darcy's law above.

The law is a storage law, with the content $\theta$. Its capacity of the
step is the specific moisture capacity:

$$
\frac{d\theta}{dp} = (\theta_s - \theta_r) \, \alpha \, (n - 1) \,
(\alpha s)^{n - 1} \left[ 1 + (\alpha s)^n \right]^{1/n - 2} + S
\quad (p < 0).
$$ (df-moisture-capacity)

It should be noted that this capacity is never coded in fempy, since it
is the tangent of the content. It varies by orders of magnitude along
the curve, which is the reason why the content form
{eq}`df-content-step` is used. For small suctions, $k_r \approx 1 - 2 \,
(\alpha s)^{n - 1}$. Therefore, for $n < 2$, the slope of the
permeability with respect to the pressure is unbounded at the onset of
suction. Newton's iterations may then need the line search, or shorter
steps, near the water table. The effective saturation is kept as the
state of the law and recomputed at each step, since the law has no
hysteresis. Other physics can read it under the name "p.saturation",
e.g. in an {class}`~fempy.materials.of`. The symbols correspond to the
arguments and the state of the law as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbf{K}$, $\mu$, $\rho_f \mathbf{g}$ | `K`, `mu`, `weight` | as in {class}`~fempy.materials.Darcy`, $\mathbf{K}$ of the saturated medium |
| $\alpha$, $n$ | `alpha`, `n` | the parameters of the retention curve, $n > 1$ |
| $\theta_r$, $\theta_s$ | `theta_r`, `theta_s` | the residual and the saturated water contents (by default 0 and 1) |
| $S$ | `storage` | the specific storage (by default 0) |
| $S_e$ | state `"saturation"` | the effective saturation |
| $\theta$ | result `"content"` | the water content |

## Related laws

The freezing of a porous medium is described by
{class}`~fempy.freezing.Freezing`, which is a storage law of the heat
(see [Freezing](freezing.md)). Its content is the enthalpy, which
includes the latent heat of the pore water, and its state is the ice
saturation, with the hysteresis of supercooling. The diffusion laws also
take part in the couplings of the fields. For example, the temperature
gives the thermal strain of a solid. In Biot's consolidation, the
content of the pore water in a {class}`~fempy.model.Flow` model changes
not only through its storage coefficient, but also with the volumetric
strain of the skeleton. Moreover, a {class}`~fempy.model.Diffusion`
model with a {class}`~fempy.model.Reaction` gives the nonlocal
equivalent strain of gradient damage (see [Damage and
fatigue](damage.md#gradient-damage)). Finally, these couplings and the
schemes of their solution are described in [Coupled
fields](../methods/coupling.md).

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\phi$ | potential | `phi` of {class}`~fempy.materials.Diffusive` |
| $T$ | temperature | field `T` of {class}`~fempy.model.Heat` |
| $p$ | pore pressure, positive in compression | field `p` of {class}`~fempy.model.Flow` |
| $c$ | concentration | field `c` of {class}`~fempy.model.Diffusion` |
| $m$ | content, i.e. the stored quantity per unit volume | result `"content"`, `content` of {class}`~fempy.materials.Diffusive` |
| $\mathbf{q}$ | flux | result `"flux"` |
| $f$ | source per unit volume | `f` of {class}`~fempy.model.Load` |
| $\mathbf{k}$, $k$ | conductivity, a tensor or a number | `k` of {class}`~fempy.materials.Fourier` |
| $C$ | capacity per unit volume | `rho` and `c`, `storage` or `capacity` of {class}`~fempy.materials.Material` |
| $\rho$, $c_p$ | density, specific heat | `rho`, `c` of {class}`~fempy.materials.Material` |
| $\bar{\phi}$ | prescribed value of the potential | `value` of {class}`~fempy.constraints.Dirichlet` |
| $\bar{q}$ | prescribed flux into the body | `f` of {class}`~fempy.model.Load` on a boundary |
| $h$, $\phi_\infty$ | film coefficient, ambient value | `h`, `T_inf` of {class}`~fempy.model.Convection` |
| $\epsilon$, $\sigma_{SB}$ | emissivity, Stefan-Boltzmann constant | `emissivity`, `sigma` of {class}`~fempy.model.Radiation` |
| $T_0$ | absolute temperature of the zero of the scale of $\phi$ | `offset` of {class}`~fempy.model.Radiation` |
| $\phi_{sky}$ | temperature of the surroundings | `T_sky` of {class}`~fempy.model.Radiation` |
| $\Gamma_q$, $\Gamma_h$, $\Gamma_r$ | parts of the boundary with a prescribed flux, convection and radiation | `where` of {class}`~fempy.model.Load`, {class}`~fempy.model.Convection`, {class}`~fempy.model.Radiation` |
| $v$ | test function | |
| $\kappa$, $\phi_r$ | coefficient and value of a reaction | `coef`, `value` of {class}`~fempy.model.Reaction` |
| $\mathbf{D}$ | diffusivity | `D` of {class}`~fempy.materials.Fick` |
| $k_1$, $k_2$, $k_3$ | conductivities in the material axes | |
| $\mathbf{Q}$ | rotation, with the material axes as its columns | {func}`~fempy.materials.rotation` |
| $\mathbf{K}$ | permeability | `K` of {class}`~fempy.materials.Darcy`, {class}`~fempy.materials.VanGenuchten` |
| $\mu$ | viscosity of the fluid | `mu` of {class}`~fempy.materials.Darcy` |
| $\rho_f \mathbf{g}$ | weight of the fluid per unit volume | `weight` of {class}`~fempy.materials.Darcy` |
| $N_a$ | shape function of the node $a$ | |
| $M_{ab}$ | capacity matrix, Eq. {eq}`df-capacity` | {meth}`~fempy.model.Model.damping` |
| $F_a$ | sources and boundary terms at the node $a$ | |
| $\theta$ | water content per unit volume | result `"content"` of {class}`~fempy.materials.VanGenuchten` |
| $k_r$ | relative permeability, Eq. {eq}`df-mualem` | |
| $s$ | suction, $\max(-p, 0)$ | |
| $\theta_r$, $\theta_s$ | residual and saturated water contents | `theta_r`, `theta_s` of {class}`~fempy.materials.VanGenuchten` |
| $S_e$ | effective saturation | state `"saturation"`, {meth}`~fempy.materials.VanGenuchten.saturation` |
| $S$ | specific storage | `storage` of {class}`~fempy.materials.VanGenuchten` |
| $\alpha$, $n$ | parameters of the retention curve | `alpha`, `n` of {class}`~fempy.materials.VanGenuchten` |
| $r$, $r_1$, $r_2$ | radius, inner and outer radii of a hollow cylinder | |
| $k_0$, $\beta$ | constants of a conductivity linear in the temperature | |

## Verification

The laws are verified by the tests in `fempy/tests/test_diffusion.py`,
`fempy/tests/test_physics.py`, `fempy/tests/test_storage.py` and
`fempy/tests/test_coupling.py`. The following problems are considered:

- The steady conduction between two prescribed temperatures gives a
  linear temperature with a constant flux, also through two layers in
  series. The parabolic profile due to a uniform source is exact with
  quadratic elements.
- A linear temperature on the boundary of a square is the solution for
  any constant conductivity, also rotated, with $3 \times 3$ or $2
  \times 2$ components.
- A hollow cylinder with the temperatures of one and zero at its radii
  $r_1 < r_2$ is considered. Its temperature $\ln(r_2 / r) / \ln(r_2 /
  r_1)$ at the radius $r$ and its heat flow are checked, together with a
  solid cylinder with a uniform source. Both problems are axisymmetric.
- The hydrostatic pressure of Darcy's law under gravity is obtained
  without a flow. Moreover, the matrices of the three laws with one
  coefficient are shown to be the same.
- The nonlinear conductivity $k_0 (1 + \beta T)$, with the constants
  $k_0$ and $\beta$, is given as a law and as an
  {class}`~fempy.materials.of` of the own temperature. It is compared
  with the solution obtained by the Kirchhoff transform. A conductivity
  graded in space is compared with its closed form.
- The temperature at an end under a prescribed flux, and its derivative
  with respect to the conductivity, are compared with the closed forms.
- The temperature at a boundary with convection and with radiation is
  compared with the balance of the fluxes, and its derivative with
  respect to the film coefficient is checked.
- A convection with a time-varying ambient value and a reaction are
  solved with the matrix assembled once, and by Newton's iterations at
  each step. The derivative is compared with finite differences.
- The decay of a sine mode in a slab of unit length, $\mathrm{e}^{-\pi^2
  k t / \rho c_p} \sin \pi x$, is used to check the orders of BDF of the
  first and the second order. The step matrix is kept over steps of
  equal lengths.
- The capacity matrices of the three physics are checked. A linear
  storage law, $m = C \phi$, is compared with the same capacity, and a
  storage law is shown to replace the capacity of its element group
  only.
- The hydrostatic pressure of the unsaturated flow below and above the
  water table is obtained by the steady solve.
- The water redistributes in a closed column, wet over dry, and its
  total amount stays constant to $10^{-10}$ with both orders of BDF, in
  physical and in scaled units. The enthalpy of a freezing slab is also
  kept to round-off.

The laws are used in {doc}`/examples/floor_heating`, which presents the
transient heating of a floor by pipes, with the convection to the room.
They are also used in {doc}`/examples/pumping_test`, which presents the
axisymmetric transient flow to a well in a confined aquifer. The results
of the latter are compared with the solution of Theis.

## References

```{footbibliography}
```
