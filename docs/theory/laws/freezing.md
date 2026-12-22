# Freezing

When water-saturated porous materials, such as soils, rocks or concrete,
are exposed to temperatures below zero, the water in their pores
freezes. This process affects both the heat transfer and the mechanical
behaviour of the material. Water in small pores freezes at lower
temperatures than water in large ones, so that freezing takes place over
a range of temperatures, and the latent heat is released gradually
within this range. The ice that forms has a different conductivity and
heat capacity than liquid water. Moreover, ice is less dense than water,
so it occupies a larger volume. As a result, liquid water is expelled
from the pores or, if it cannot escape, the pore pressure rises and the
solid skeleton is loaded.

Both of these aspects are covered by the module {mod}`fempy.freezing`.
The heat transfer is described by the law
{class}`~fempy.freezing.Freezing`, which is a storage law with the
enthalpy as its content and the ice saturation as its state variable.
The mechanical part is described by
{class}`~fempy.freezing.FreezingStorage`, which gives the water content
of freezing pores according to Coussy{footcite:p}`coussy2005`. This
effect couples the temperature, the pressure of the liquid and the
deformation of the skeleton.

In what follows, the enthalpy and the freezing curve are introduced
first. Then the supercooling of water and the resulting hysteresis of
the ice saturation are discussed. Next, the pressure of ice in the pores
is given, and the water content of freezing pores is presented. Finally,
the properties of water and ice used in fempy are listed. The notation
follows [Notation and conventions](../notation.md), and the heat
balance, with its transient term in the content form, is described in
[Diffusion and storage](diffusion.md).

## Enthalpy and the freezing curve

Let us consider a porous material whose pores are fully saturated with
water. The fraction of the pore volume that is filled with ice is called
the *ice saturation* and is denoted by $S$. The remaining part of the
pores, $1 - S$, is filled with liquid water. In equilibrium, the ice
saturation depends on the temperature $T$ only, and this relation is
called the *freezing curve*. It is assumed that the ice saturation grows
from zero at the melting point $T_f$ to one at the temperature $T_f -
\Delta T$, where $\Delta T$ is the *freezing range*. The width of this
range reflects the distribution of pore sizes, since water in smaller
pores freezes at a larger undercooling{footcite:p}`coussy2005`. In
{class}`~fempy.freezing.Freezing`, the freezing curve has the following
smooth form:

$$
S_f(T) = 3 \xi^2 - 2 \xi^3, \qquad
\xi = \min\left[ \max\left( \frac{T_f - T}{\Delta T}, 0 \right), 1
\right].
$$ (fz-curve)

The slope of this curve vanishes at both ends of the freezing range.
Thus both the ice saturation and its derivative are continuous functions
of the temperature.

The heat content of the material is its *enthalpy* per unit volume,
measured from the liquid state at the melting point. It is given by:

$$
H = C(S) \, (T - T_f) - L \, S,
$$ (fz-enthalpy)

where $L$ is the latent heat per unit volume of a material whose pores
are completely filled with ice. It is computed as $L = \rho_i \, L_i \,
\phi$, where $\rho_i$ is the density of ice, $L_i$ is the latent heat of
fusion of ice per unit mass and $\phi$ is the porosity. For example, for
a porosity of 0.12 one obtains $L \approx 36.7$ MJ/m³. The heat capacity
and the conductivity also change with the ice saturation. It is assumed
that they vary linearly between the values for the unfrozen material,
$C$ and $\mathbf{k}$, and the values for the frozen one, $C_f$ and
$\mathbf{k}_f$, i.e.:

$$
C(S) = C + (C_f - C) \, S, \qquad
\mathbf{k}(S) = \mathbf{k} + (\mathbf{k}_f - \mathbf{k}) \, S.
$$ (fz-mixing)

The heat flux is given by Fourier's law, $\mathbf{q} = -\mathbf{k}(S) \,
\nabla T$. The ice saturation used in the flux is the one computed for
the current temperature, as described in [Capacity and
storage](diffusion.md#capacity-and-storage). The conductivities can be
given as numbers or as tensors, in the same way as in
{class}`~fempy.materials.Fourier`. If a number is mixed with a tensor,
it is treated as an isotropic tensor.

The derivative of the enthalpy with respect to the temperature along the
freezing curve is called the *apparent heat capacity*. It follows from
Eqs. {eq}`fz-enthalpy` and {eq}`fz-mixing` that:

$$
\frac{dH}{dT} = C(S) + \left[ L - (C_f - C) \, (T - T_f) \right]
\left| \frac{dS_f}{dT} \right|.
$$ (fz-apparent)

The second term represents the latent heat. It is largest in the middle
of the freezing range, where the slope of the curve {eq}`fz-curve` is
equal to $3 / (2 \Delta T)$. Thus the latent heat $L$ is released over
the freezing range with a peak of about $3 L / (2 \Delta T)$. For a
porosity of 0.12 and a freezing range of 1 K, this peak is about 55
MJ/m³/K, which is approximately 25 times the heat capacity of concrete.

For this reason, {class}`~fempy.freezing.Freezing` is formulated as a
storage law, with the enthalpy {eq}`fz-enthalpy` as its content. The
reasoning for this choice is as follows. If the transient term were
written as $(dH / dT) \, \dot{T}$ with the apparent heat capacity, the
capacity at a single temperature would be used for the whole step. When
the temperature at a point crosses a part of the freezing range within a
step, some latent heat would then be lost or gained. In the content
form, the change of the enthalpy in a step is computed exactly, as the
difference of its values (see [Capacity and
storage](diffusion.md#capacity-and-storage)). This is known as the
enthalpy method for phase change problems on a fixed
mesh{footcite:p}`voller1990`. As a result, the enthalpy of a closed body
is conserved to round-off. The apparent heat capacity {eq}`fz-apparent`
is used only as the tangent in Newton's iterations. It is obtained by
automatic differentiation and is never coded explicitly in fempy.
However, for a narrow freezing range the tangent changes rapidly within
a step, and Newton's method needs a line search to converge. Therefore
an analysis turns the line search on automatically for models with
storage laws.

The ice saturation is the state variable of the law. Other physics can
read it under the name "T.ice", e.g. in an {class}`~fempy.materials.of`
of a solid that becomes stiffer when frozen. At the start of an
analysis, the ice saturation is equal to zero, unless it is given to the
analysis, e.g. `Analysis(heat, u=T_init, state={"ice": S_init})`. The
content at the start is then $H(T_{init}, S_{init})$, where $T_{init}$
and $S_{init}$ are the initial temperature and ice saturation. Thus it
includes the latent heat of the initial ice. Without undercooling (see
below), the ice saturation follows the temperature alone, so that a body
below the melting point starts with the ice of its temperature. With
undercooling, the given ice saturation is kept between the freezing and
the melting curves, e.g. in a body that froze earlier and is now warmed,
while a value outside them is moved onto the nearer curve at the start,
without exchanging heat.

Freezing curves are often measured as the frozen fraction $f$ of the
pore water by mass. Such a curve can be converted to the ice saturation
using the relation:

$$
S = \frac{\rho_w \, f}{\rho_w \, f + \rho_i \, (1 - f)},
$$ (fz-mass-fraction)

where $\rho_w$ is the density of water. The ice saturation is larger
than the mass fraction, since ice occupies a larger volume than the same
mass of water. The symbols used above correspond to the arguments and
the state of the law as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbf{k}$, $\mathbf{k}_f$ | `k`, `k_f` | the conductivities of the unfrozen and the frozen material, numbers or tensors (`k_f` by default `k`) |
| $C$, $C_f$ | `C`, `C_f` | the heat capacities per volume, $\rho \, c_p$, with the density $\rho$ and the specific heat $c_p$ (`C_f` by default `C`) |
| $L$ | `L` | the latent heat per volume of pores full of ice, `L_ICE * RHO_ICE * phi` |
| $T_f$, $\Delta T$ | `Tf`, `dT` | the melting point (by default 0) and the freezing range (by default 1) |
| $\Delta T_s$ | `supercool` | the undercooling of nucleation (by default 0), see below |
| $S$ | state `"ice"` | the ice saturation, "T.ice" for other physics |
| $H$ | result `"content"` | the enthalpy |

## Supercooling and hysteresis

Water in a pore does not freeze at the equilibrium temperature unless
ice crystals are already present to grow from. Without nucleation, the
water remains liquid below this temperature, i.e. it is *supercooled*.
On the other hand, ice that has already formed melts close to the
equilibrium temperature. As a result, freezing and melting follow
different curves. In {class}`~fempy.freezing.Freezing`, the melting
curve is assumed to be the equilibrium curve {eq}`fz-curve`. The
freezing curve is the same curve shifted by the *undercooling of
nucleation* $\Delta T_s$. Between these two curves the ice saturation
does not change. This is written as follows:

$$
S = \min\left\{ \max\left[ S_n, \, S_f(T + \Delta T_s) \right], \,
S_f(T) \right\},
$$ (fz-hysteresis)

where $S_n$ is the ice saturation at the end of the previous step.

Let us consider the consequences of this rule. On cooling, the water
remains liquid down to the temperature $T_f - \Delta T_s$, and then it
freezes along the shifted curve. On warming, the ice melts along the
curve that starts at the melting point. When the temperature change is
reversed between the curves, the ice saturation remains constant until
the temperature reaches the other curve. In this region $dS / dT = 0$,
so the apparent heat capacity is equal to $C(S)$, and no latent heat is
released or absorbed. It should be noted that the rule does not depend
on the rate of the temperature change. Moreover, for a given $S_n$, the
ice saturation within a step depends on the temperature only. Thus the
content and its tangent are obtained in the same way as above. In the
default case, $\Delta T_s = 0$, both curves coincide and $S = S_f(T)$,
so that the ice saturation has no memory.

## Pressure of the ice

Below the melting point, ice and liquid water can coexist in a pore in
equilibrium only if their pressures differ. This difference is the
capillary pressure of the curved interface between the ice and the
liquid. It follows from the Clapeyron equation, linearized about the
melting point at atmospheric pressure{footcite:p}`coussy2005`. Thus the
pressure of ice $p_C$ is given by:

$$
p_C = p + \Delta s \, \langle T_f - T \rangle, \qquad
\Delta s = \frac{\rho_i \, L_i}{T_m},
$$ (fz-ice-pressure)

where $p$ is the pressure of the liquid, $\langle \cdot \rangle$ denotes
the positive part and $T_m = 273.15$ K is the melting point on the
absolute scale. The coefficient $\Delta s \approx 1.12$ MPa/K is the
entropy of fusion per unit volume of ice. The subscript $C$ (crystal)
follows the notation of Coussy. In fempy, the pressure of ice is
computed by {func}`~fempy.freezing.ice_pressure`.

Equation {eq}`fz-ice-pressure` also gives another interpretation of the
freezing curve. Since the capillary pressure $p_C - p = \Delta s \,
(T_f - T)$ is proportional to the undercooling, the ice saturation can
be regarded as a function of the capillary pressure. Thus the freezing
curve may be read as the capillary curve of ice and liquid water. In
particular, a freezing range of 1 K corresponds to capillary pressures
up to about 1.12 MPa. The pressure of ice loads the solid skeleton, as
described in the next section.

## Water content of freezing pores

Let us now consider the flow of liquid water in freezing pores. The
liquid flows according to Darcy's law, in a {class}`~fempy.model.Flow`
model of its pressure $p$, while the ice does not move. Therefore the
total mass of water, both liquid and frozen, is conserved. This mass per
unit volume, divided by the reference density of the liquid $\rho_{L0}$,
is the content $m$ in the balance equation {eq}`df-balance` of the flow.
It is given by:

$$
m = \frac{\phi_L \, \rho_L + \phi_C \, \rho_C}{\rho_{L0}},
$$ (fz-water-content)

where $\phi_L$ and $\phi_C$ are the *partial porosities* of the liquid
and the ice, i.e. their volumes per unit reference volume of the
material, and $\rho_L$ and $\rho_C$ are their densities.

The partial porosities follow from Coussy's linearized poroelasticity of
freezing materials{footcite:p}`coussy2005,coussy2008`. The main idea is
that the pore volume changes with the strain, the pressures and the
temperature, and that each phase takes a part of this change
proportional to its saturation. This is written as follows:

$$
\phi_J = S_J \left[ \phi + b \operatorname{tr}
\boldsymbol{\varepsilon} + \frac{p^*}{N} - a_\phi \, (T - T_0)
\right], \qquad
p^* = S_L \, p + S_C \, p_C, \qquad J = L, C,
$$ (fz-porosities)

where $S_C = S$ and $S_L = 1 - S$ are the saturations of the ice and the
liquid, $b$ is the Biot coefficient and $p^*$ is the *equivalent pore
pressure*. The Biot modulus $N$ of the solid matrix is given by $1 / N =
(b - \phi) / K_s$, where $K_s$ is the bulk modulus of the solid grains.
The thermal expansion of the pores is $a_\phi = 3 \alpha \, (b - \phi)$,
where $\alpha$ is the coefficient of linear thermal expansion of the
skeleton, and $T_0$ is the temperature at which there is no thermal
strain.

Both the liquid and the ice are compressible, and their densities change
with the temperature. This is taken into account as follows:

$$
\rho_L = \rho_w(T) \left( 1 + \frac{p}{K_w} \right), \qquad
\rho_C = \rho_i \left[ 1 + \frac{p_C}{K_i} - \beta_i \,
(T - T_f) \right],
$$ (fz-densities)

where $\rho_w(T)$ is the density of water at atmospheric pressure, which
is anomalous below 4 °C (see [Water and ice](#water-and-ice)), $K_w$ and
$K_i$ are the bulk moduli of water and ice, and $\beta_i$ is the
coefficient of volumetric thermal expansion of ice. The reference
density of the liquid is $\rho_{L0} = \rho_w(T_0)$.

The changes of the porosities and the densities are small. Thus, when
Eqs. {eq}`fz-porosities` and {eq}`fz-densities` are substituted into Eq.
{eq}`fz-water-content` and the products of these small changes are
neglected, the following linearized form of the content is obtained:

$$
\begin{aligned}
m = \phi &- (1 - r) \, \phi \, S
+ \phi \left[ (1 - S) \left( \frac{p}{K_w} + w \right)
+ r \, S \left( \frac{p_C}{K_i} - \beta_i \, (T - T_f) \right)
\right]
\\
&+ (1 - S + r \, S) \left[ b \operatorname{tr}
\boldsymbol{\varepsilon} + \frac{p^*}{N} - a_\phi \, (T - T_0)
\right],
\end{aligned}
$$ (fz-content-linear)

where $r = \rho_i / \rho_{L0}$ and $w = \rho_w(T) / \rho_{L0} - 1$. Each
term of this equation has a clear physical meaning. The second term is
the water expelled by freezing. Since ice occupies about 9% more volume
than the water it forms from, the content of the pores decreases by $1 -
r \approx 0.083$ per unit of the pore volume that freezes. The third
term accounts for the compressibility of the liquid and the ice, and for
their thermal expansion. Finally, the last term is the change of the
pore volume, which is shared by the liquid and the ice. This change is
caused by the strain, by the equivalent pressure $p^*$ and by the
temperature. It should be noted that $p^*$ includes the pressure of ice,
which compresses the pores filled with the liquid.

Two special cases are worth mentioning. First, in unfrozen pores, where
$S = 0$, the content reduces to that of Biot's poroelasticity with the
thermal terms, $m - \phi = b \operatorname{tr}
\boldsymbol{\varepsilon} + p / M + \phi \, w - a_\phi \, (T - T_0)$.
Here $1 / M = \phi / K_w + 1 / N$ is the storage coefficient, as in
{class}`~fempy.coupling.BiotStorage`. Second, if the grains, the liquid
and the ice are incompressible and the thermal terms are neglected, only
three terms remain. These are the Biot term, the expulsion and the share
of the ice in the change of the pore volume, i.e. $m - \phi = b
\operatorname{tr} \boldsymbol{\varepsilon} - (1 - r) \, \phi \, S - (1 -
r) \, b \, S \operatorname{tr} \boldsymbol{\varepsilon}$.

In fempy, the content {eq}`fz-content-linear`, without its constant term
$\phi$, is added to the flow model by
{class}`~fempy.freezing.FreezingStorage`. It depends on the pressure,
the temperature, the ice saturation "T.ice" of a
{class}`~fempy.freezing.Freezing` law and the strain of the solid. Its
tangent with respect to all these variables is obtained by automatic
differentiation. {class}`~fempy.freezing.FreezingStorage` replaces both
{class}`~fempy.coupling.BiotStorage` and the storage coefficient of the
material, so it is an error to use it together with either of them.

The corresponding stress in the solid is given by:

$$
\boldsymbol{\sigma} = \boldsymbol{\sigma}' - b \, p^* \, \mathbf{I}
= \boldsymbol{\sigma}' - b \, (S_L \, p + S_C \, p_C) \, \mathbf{I}.
$$ (fz-stress)

This stress is obtained with an {class}`~fempy.coupling.EffectiveStress`
of the two pressures, weighted by their saturations, together with a
{class}`~fempy.coupling.ThermalExpansion` of the skeleton. It should be
noted that the weights $b \, S_J$ of the pressures in the stress are
equal to the coefficients of the strain in the partial porosities
{eq}`fz-porosities`. This is required by the symmetry of Coussy's
equations.

The model predicts two different responses of an undrained specimen,
depending on the stiffness of its skeleton{footcite:p}`coussy2008`. If
the skeleton is stiff, the expelled water raises the pressure of the
liquid. On the other hand, if the skeleton is soft, the pressure of ice
opens the pores and the liquid is sucked in, so that $p < 0$. The latter
effect is called *cryo-suction*.

The model has some limitations. First, air voids and unsaturated pores
are not taken into account. Second, the freezing curve is a function of
the temperature, $S(T)$, and not of the capillary pressure, $S(p_C -
p)$. Third, only small changes of the porosity are considered. In
addition, the permeability of partly frozen pores is not changed by the
model. It is defined by the flow law, which may depend on the ice
saturation, e.g. `flow=of("T.ice", lambda s: Darcy(K(s)))`.

The parameters of {class}`~fempy.freezing.FreezingStorage`, other than
the names of the fields, are taken from the materials of the element
groups. The values given to the effect are used as defaults. The symbols
correspond to these parameters as follows:

| symbol | fempy | |
|---|---|---|
| $b$, $\phi$ | `biot`, `porosity` | the Biot coefficient and the porosity |
| $K_s$ | `K_s` | the bulk modulus of the grains, by default $K / (1 - b)$ with the drained bulk modulus $K$ (`K` or that of an elastic `solid`); `np.inf`: incompressible |
| $K_w$, $K_i$ | `K_water`, `K_ice` | the bulk moduli of the water and the ice |
| $\rho_w$, $\rho_i$ | `rho_water`, `rho_ice` | the densities: of the water, a number or a function of $T$ (by default Kell's, $T$ in °C), and of the ice |
| $\beta_i$ | `beta_ice` | the volumetric thermal expansion of the ice |
| $\alpha$, $T_0$ | `alpha`, `T0` | the linear thermal expansion of the skeleton (a tensor: $3 \alpha$ is its trace) and the temperature without thermal strain, as of {class}`~fempy.coupling.ThermalExpansion` |
| $T_f$, $\Delta s$ | `Tf`, `ds` | the melting point, as of {class}`~fempy.freezing.Freezing` (by default 0), and the coefficient of the ice pressure |
| | `thermal` | whether the thermal terms are included (by default yes); without them $w = 0$, $a_\phi = \beta_i = 0$ and $\rho_{L0} = \rho_w(T_f)$ |
| $S$ | `"T.ice"` | the ice saturation of {class}`~fempy.freezing.Freezing` |

## Water and ice

The density of liquid water at atmospheric pressure is computed in fempy
by Kell's formula{footcite:p}`kell1975`, implemented in
{func}`~fempy.freezing.water_density`. The coefficient of volumetric
thermal expansion of water, {func}`~fempy.freezing.water_expansion`, is
obtained from its derivative. Both are given by:

$$
\rho_w(T) = \frac{a_0 + a_1 T + a_2 T^2 + a_3 T^3 + a_4 T^4
+ a_5 T^5}{1 + a_6 T}, \qquad
\beta_w = -\frac{d \ln \rho_w}{dT},
$$ (fz-kell)

where $T$ is in °C and $a_k$ are Kell's coefficients, with $a_0 =
999.83952$ kg/m³. The formula was fitted to the data between 0 and 150
°C. Nevertheless, it agrees with the tabulated densities within 0.005
kg/m³ between -30 and 40 °C, including supercooled water. The density
has its maximum at 3.98 °C, and below this temperature the thermal
expansion coefficient is negative. For example, it is equal to $-6.8
\cdot 10^{-5}$ 1/K at 0 °C and $-6.6 \cdot 10^{-4}$ 1/K at -20 °C, while
at 20 °C it is equal to $2.07 \cdot 10^{-4}$ 1/K.

The constants of water and ice at 0 °C and atmospheric pressure are
listed below. They are used as the defaults of
{class}`~fempy.freezing.FreezingStorage` and
{func}`~fempy.freezing.ice_pressure`.

| constant | value | |
|---|---|---|
| {data}`~fempy.freezing.RHO_WATER` | 999.84 kg/m³ | the density of water, $\rho_w(0)$ |
| {data}`~fempy.freezing.RHO_ICE` | 916.7 kg/m³ | the density of ice Ih, $\rho_i$ |
| {data}`~fempy.freezing.K_WATER` | 1.97 GPa | the bulk modulus of water, $K_w$ |
| {data}`~fempy.freezing.K_ICE` | 8.8 GPa | the bulk modulus of ice, $K_i$ |
| {data}`~fempy.freezing.BETA_ICE` | $1.6 \cdot 10^{-4}$ 1/K | the volumetric thermal expansion of ice, $\beta_i$ |
| {data}`~fempy.freezing.MU_WATER` | $1.79 \cdot 10^{-3}$ Pa s | the viscosity of water, e.g. for Darcy's law |
| {data}`~fempy.freezing.L_ICE` | 333.55 kJ/kg | the latent heat of fusion of ice, $L_i$ |
| {data}`~fempy.freezing.T_MELT` | 273.15 K | the melting point of ice, $T_m$ |
| {data}`~fempy.freezing.DS_ICE` | 1.119 MPa/K | $\Delta s = \rho_i \, L_i / T_m$ |

## Related laws

The law {class}`~fempy.freezing.Freezing` is a storage law, as described
in [Diffusion and storage](diffusion.md). In this respect it is similar
to {class}`~fempy.materials.VanGenuchten`, whose retention curve of
water and air plays the role of the freezing curve. The ice saturation,
read as "T.ice", can be used in the laws of other physics, for example
to describe the stiffness of frozen soil or the permeability of partly
frozen pores. {class}`~fempy.freezing.FreezingStorage` is a coupling
effect which extends {class}`~fempy.coupling.BiotStorage`, and it is
used together with {class}`~fempy.coupling.EffectiveStress` and
{class}`~fempy.coupling.ThermalExpansion`. These effects and the schemes
of the solution are described in [Coupled
fields](../methods/coupling.md). Finally, the stresses caused by ice can
drive the damage and fatigue described in [Damage and
fatigue](damage.md) during cycles of freezing and thawing.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $S$ | ice saturation, the fraction of the pore volume filled with ice | state `"ice"` of {class}`~fempy.freezing.Freezing`, read as `"T.ice"` |
| $T$ | temperature | the field `T` of {class}`~fempy.model.Heat` |
| $T_f$ | melting point | `Tf` of {class}`~fempy.freezing.Freezing` |
| $\Delta T$ | freezing range | `dT` of {class}`~fempy.freezing.Freezing` |
| $S_f$ | equilibrium freezing curve, Eq. {eq}`fz-curve` | |
| $\xi$ | normalized undercooling in the freezing range | |
| $H$ | enthalpy per unit volume, Eq. {eq}`fz-enthalpy` | result `"content"` |
| $C(S)$, $\mathbf{k}(S)$ | heat capacity and conductivity of a partly frozen material, Eq. {eq}`fz-mixing` | |
| $C$, $C_f$ | heat capacities per unit volume of the unfrozen and the frozen material | `C`, `C_f` of {class}`~fempy.freezing.Freezing` |
| $L$ | latent heat per unit volume of pores full of ice | `L` of {class}`~fempy.freezing.Freezing` |
| $\rho_i$ | density of ice | `rho_ice` of {class}`~fempy.freezing.FreezingStorage`, {data}`~fempy.freezing.RHO_ICE` |
| $L_i$ | latent heat of fusion of ice per unit mass | {data}`~fempy.freezing.L_ICE` |
| $\phi$ | porosity | `porosity` of {class}`~fempy.freezing.FreezingStorage` |
| $\mathbf{k}$, $\mathbf{k}_f$ | conductivities of the unfrozen and the frozen material | `k`, `k_f` of {class}`~fempy.freezing.Freezing` |
| $\mathbf{q}$ | heat flux | result `"flux"` |
| $T_{init}$, $S_{init}$ | initial temperature and ice saturation | `u` and `state` of {class}`~fempy.analysis.Analysis` |
| $f$ | frozen fraction of the pore water by mass | |
| $\rho_w$ | density of water at atmospheric pressure, Eq. {eq}`fz-kell` | `rho_water` of {class}`~fempy.freezing.FreezingStorage`, {func}`~fempy.freezing.water_density` |
| $\rho$, $c_p$ | density and specific heat of the material | `rho`, `c` of {class}`~fempy.materials.Material` |
| $\Delta T_s$ | undercooling of nucleation | `supercool` of {class}`~fempy.freezing.Freezing` |
| $S_n$ | ice saturation at the end of the previous step | `S_old` of {meth}`Freezing.ice <fempy.freezing.Freezing.ice>` |
| $p_C$ | pressure of ice, Eq. {eq}`fz-ice-pressure` | {func}`~fempy.freezing.ice_pressure` |
| $p$ | pressure of the liquid | the field `p` of {class}`~fempy.model.Flow` |
| $\Delta s$ | entropy of fusion per unit volume of ice | `ds` of {func}`~fempy.freezing.ice_pressure`, {data}`~fempy.freezing.DS_ICE` |
| $T_m$ | melting point on the absolute scale | {data}`~fempy.freezing.T_MELT` |
| $\rho_{L0}$ | reference density of the liquid | |
| $m$ | water content, Eq. {eq}`fz-content-linear` | {class}`~fempy.freezing.FreezingStorage` |
| $\phi_L$, $\phi_C$ | partial porosities of the liquid and the ice, Eq. {eq}`fz-porosities` | |
| $\rho_L$, $\rho_C$ | densities of the liquid and the ice, Eq. {eq}`fz-densities` | |
| $S_L$, $S_C$ | saturations of the liquid and the ice, $1 - S$ and $S$ | |
| $p^*$ | equivalent pore pressure | `p` of {class}`~fempy.coupling.EffectiveStress` |
| $N$ | Biot modulus of the solid matrix | |
| $a_\phi$ | volumetric thermal expansion of the pores | |
| $T_0$ | temperature without thermal strain | `T0` of {class}`~fempy.freezing.FreezingStorage` and {class}`~fempy.coupling.ThermalExpansion` |
| $K_s$ | bulk modulus of the solid grains | `K_s` of {class}`~fempy.freezing.FreezingStorage` |
| $\alpha$ | linear thermal expansion of the skeleton | `alpha` of {class}`~fempy.freezing.FreezingStorage` |
| $K_w$, $K_i$ | bulk moduli of water and ice | `K_water`, `K_ice` of {class}`~fempy.freezing.FreezingStorage` |
| $\beta_i$ | volumetric thermal expansion of ice | `beta_ice` of {class}`~fempy.freezing.FreezingStorage` |
| $r$ | ratio of the densities of ice and of the liquid | |
| $w$ | relative change of the density of water with the temperature | |
| $1 / M$ | storage coefficient of unfrozen pores | `storage` of {class}`~fempy.materials.Material` |
| $a_k$ | Kell's coefficients, Eq. {eq}`fz-kell` | |
| $\beta_w$ | volumetric thermal expansion of water | {func}`~fempy.freezing.water_expansion` |

## Verification

The laws are verified by the tests in `fempy/tests/test_storage.py`,
`fempy/tests/test_freezing_storage.py` and
`fempy/tests/test_initial_state.py`. The following problems are
considered:

- The freezing front in a slab is compared with Neumann's solution of
  the Stefan problem{footcite:p}`carslaw1959`. The slab is initially at
  5 °C, and its face is held at -10 °C for one day. The properties of
  ice and water are equal, and the freezing range is narrow. The
  temperature agrees within 0.1 K and the position of the front within 2
  mm, for BDF of the first and the second order.
- The enthalpy of an insulated slab, initially half frozen and half
  warm, is conserved to round-off over one day, for both orders of BDF.
  The hysteresis and different properties of the frozen material are
  included.
- The ice saturation is followed through a cycle with an undercooling of
  2 and a freezing range of 1. The water is liquid at -1, frozen at -4,
  still frozen at -1 on warming, half frozen at -0.5 and melted at 1.
- A storage law is integrated by BDF by default, while a steady analysis
  by Static ignores the enthalpy. In addition, a solid that is twice as
  stiff when frozen reads the ice saturation "T.ice".
- An insulated body at -5 °C with an undercooling of 10 is heated by
  $10^8$ J/m³. Without initial ice it ends at 45 °C. With an initial ice
  saturation of 0.4, the ice melts and its latent heat is taken, so that
  the body ends at 25 °C, and the derivative of the final temperature
  with respect to the initial ice saturation is $-L/C$. A solid whose
  stiffness grows with the ice saturation reads the given ice from the
  first step.
- The density of water is compared with the tabulated values between -30
  and 40 °C. Its maximum at 4 °C and the negative thermal expansion
  below it are checked.
- An undrained specimen frozen at -5 °C, with half of the pores filled
  with ice, is compared with the closed-form solution. The
  compressibilities lower the pressure of the expelled water in a stiff
  skeleton about four times, and a soft skeleton sucks the liquid in.
- The undrained cooling of Coussy and Monteiro, from 5 to -20 °C, is
  compared with the closed-form solution at each step, for the
  monolithic and the staggered schemes. The specimen contracts while
  unfrozen, dilates when freezing and contracts again once frozen.
- The thermal pressurization of an undrained, constrained and unfrozen
  specimen, heated from 5 to 40 °C, is compared with the closed-form
  solution.
- For incompressible phases without the thermal terms, the content is
  reduced to Biot's content with the expulsion and the share of the ice.
  The fields of a drained run are equal to those of this reduced model
  within $10^{-9}$.

## References

```{footbibliography}
```
