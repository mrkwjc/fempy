# Verification studies

The results of fempy are verified at two levels. The first level is the
test suite in `fempy/tests`. Its tests compare the laws, the elements,
the integrators, the solvers and the derivatives with closed-form
solutions, with finite differences and with each other. They are
described in the Verification sections of the theory pages:

- the laws: [Elasticity](laws/elasticity.md#verification),
  [Plasticity](laws/plasticity.md#verification), [Damage and
  fatigue](laws/damage.md#verification),
  [Viscoelasticity](laws/viscoelasticity.md#verification),
  [Regularizations in time](laws/regularization.md#verification),
  [Diffusion and storage](laws/diffusion.md#verification) and
  [Freezing](laws/freezing.md#verification);
- the methods: [Weak form and
  discretization](methods/discretization.md#verification), [Coupled
  fields](methods/coupling.md#verification), [Time
  integration](methods/time-integration.md#verification), [Nonlinear
  solution](methods/nonlinear-solution.md#verification), [Linear
  solvers](methods/linear-solvers.md#verification),
  [Constraints](methods/constraints.md#verification) and [Derivatives of
  analyses](methods/derivatives.md#verification).

The second level, presented on this page, is formed by the studies in
the directory `verification/` of the repository. Each study solves one
problem with several models or methods on a sequence of meshes, and
compares the results with closed-form or published solutions. The
studies are too long for the test suite, and they are therefore run by
hand. In what follows, four of them are presented: the bearing capacity
of a strip footing, the factor of safety of a slope, the bearing
capacity of a footing on consolidating clay at different rates of
loading, and the size convergence of the apparent conductivity of random
cells. For each study, the problem and the references are described
first. Then the results are given, together with the commands which
reproduce them.

The scripts are not a part of the installed package. They are run from
the root of a clone of the repository, with the options given on the
command line, e.g.

```
python verification/footing.py 30 1 mc
```

The options of each script are described in its docstring. The meshes
are refined by levels, from the coarse level 0, and the size of the
elements is halved from one level to the next. All the results below
were computed on the CPU, in double precision.

(vf-footing)=
## Bearing capacity of a strip footing

Let us consider a rigid strip footing of the width $B = 2b$ on the
surface of a soil of the cohesion $c$ and the friction angle $\varphi$,
in plane strain. The footing is pressed into the soil by a prescribed
settlement, and the load levels off at the limit load $q_\mathrm{lim}$.
For a weightless soil with associated flow, the limit load is given by
Prandtl{footcite:p}`prandtl1921` as follows:

$$
\begin{aligned}
q_u &= c N_c, \qquad N_c = (N_q - 1) \cot\varphi, \\
N_q &= \mathrm{e}^{\pi \tan\varphi} \tan^2\left(\frac{\pi}{4} + \frac{\varphi}{2}\right),
\end{aligned}
$$ (vf-prandtl)

with $N_c = 2 + \pi$ at $\varphi = 0$. The same load holds for a rough
footing, under which a rigid wedge of the soil moves with the footing,
and for a smooth one, which slips freely on the soil.

Half of the footing is modelled, by symmetry. The mesh is graded towards
the edge of the footing, with 3, 7 and 15 elements under the half of the
footing at levels 0, 1 and 2. The modelled half of the domain is
$\max(12 b, 1.5 x_m)$ wide and 0.85 times as deep, where $x_m$ is the
distance from the centre of the footing to the point at which Prandtl's
mechanism reaches the surface. The elements are quadrilaterals of 8
nodes with reduced integration. The full integration locks, since the
plastic flow ties the volumetric strain to the shear strain by the
dilatancy, which is a constraint similar to the incompressibility. The
soil has $c = 1$, $E = 1000 \, c$ and $\nu = 0.3$, and the following
models of the soil are compared (see
[Plasticity](laws/plasticity.md#yield-surfaces)):

- `dp`, the surface of Drucker and Prager fitted to that of Mohr and
  Coulomb in plane strain, with the potential of Drucker and Prager;
- `mc`, the surface of Mohr and Coulomb with its own potential,
  integrated by the closed-form return in the principal stresses;
- `mcs`, the surface of Mohr and Coulomb rounded at its edges, with the
  potential of Drucker and Prager of the same fit.

The limit load is reached in two ways. In the first, Newton's method is
used with adaptive steps of the settlement and a line search. The run
stops on the plateau of the load, i.e. when the slope of the
load-settlement curve falls below $10^{-2}$ of the elastic one. In the
second, the plastic law is integrated by IMPL-EX, and the run stops at
the collapse detected by {class}`~fempy.analysis.Collapse` (see
[Regularizations in
time](laws/regularization.md#implicit-explicit-integration)).

### Weightless soil

The limit loads of the rough footing on a weightless soil, obtained by
Newton's method with associated flow, are as follows, relative to $q_u$
of Eq. {eq}`vf-prandtl`:

| $\varphi$ | Model | Level 0 | Level 1 | Level 2 |
|---|---|---|---|---|
| 0° | `dp` | 1.0503 | 1.0173 | 1.0067 |
| 0° | `mc` | 1.0499 | 1.0164 | 1.0063 |
| 20° | `dp` | 1.0522 | 1.0178 | 1.0070 |
| 20° | `mc` | 1.0520 | 1.0166 | 1.0063 |
| 30° | `dp` | 1.0538 | 1.0173 | 1.0060 |
| 30° | `mc` | 1.0512 | 1.0166 | 1.0060 |
| 30° | `mcs` | 1.0512 | 1.0154 | |

The meshes have 270, 1248 and 5412 elements at $\varphi = 0°$ and $20°$,
and 285, 1353 and 5865 at $\varphi = 30°$. At every angle, the error
decreases 2.5–3.3 times from one level to the next, and it is 0.6–0.7 %
at level 2. The model `mcs` takes 141 steps at level 1, against 15 of
the model `mc`, and therefore it is given only at levels 0 and 1. Its
flow is not associated in the deviatoric plane, and its steps stay short
near the limit, since the steps of
{meth}`~fempy.analysis.Analysis.advance` grow only after those which
converge easily. For the smooth footing (`mc`, $\varphi = 30°$), the
limit loads are 1.0185, 1.0057 and 1.0023 $q_u$ at levels 0, 1 and 2.

IMPL-EX gives a peak of the load before the collapse. For the rough
footing (`mc`, $\varphi = 30°$), the peaks are 1.0504, 1.0180 and 1.0071
$q_u$ at levels 0, 1 and 2. They differ from the plateaus of Newton's
method by less than 0.15 %, and the collapse is detected on every mesh.

These results are reproduced by the following commands, where the first
argument is $\varphi$ in degrees and the second is the level:

```
python verification/footing.py 30 1 mc
python verification/footing.py 30 1 mc smooth
python verification/footing.py 30 1 mc rough implex
```

### Derivative with respect to the friction angle

Once the limit load is reached, its derivative with respect to $\varphi$
is computed by forward-mode automatic differentiation through the whole
run, and it is compared with Prandtl's $c \, \mathrm{d}N_c /
\mathrm{d}\varphi$. The latter equals $\pi^2 / 2 + 2 \pi + 2 = 13.218$
at $\varphi = 0$, 53.817 at $\varphi = 20°$ and 137.504 at $\varphi =
30°$, per radian. The ratios of the computed derivatives to these values
are as follows:

| $\varphi$ | Model | Level 0 | Level 1 | Level 2 |
|---|---|---|---|---|
| 0° | `dp` | 1.0605 | 1.0183 | 1.0011 |
| 0° | `mc` | 1.0604 | 1.0139 | 0.9985 |
| 20° | `dp` | 1.0467 | 1.0153 | 1.0037 |
| 20° | `mc` | 1.0452 | 1.0111 | 0.9980 |
| 30° | `dp` | 1.0495 | 1.0104 | 0.9888 |
| 30° | `mc` | 1.0399 | 1.0069 | 0.9874 |

The derivatives converge to Prandtl's ones within 1.3 % at level 2. At
$\varphi = 30°$, the convergence is not monotonic, and level 1 lies
closer than level 2.

### Soil with weight

For a soil of the unit weight $\gamma$, the limit load exceeds $c N_c$.
The soil is first brought to its geostatic state in one step, and the
footing follows the settlement of the surface due to the weight.
Terzaghi{footcite:p}`terzaghi1943` approximates the limit load by the
superposition

$$
q_u^\gamma = c N_c + \gamma b N_\gamma,
$$ (vf-terzaghi)

for which $N_\gamma = 14.75$ is the exact factor of a rough footing at
$\varphi = 30°$, by the method of
characteristics{footcite:p}`martin2005`. The superposition is
conservative. By the upper bound theorem, the limit load is the minimum,
over the mechanisms, of a sum of the cohesion's and the weight's terms,
and this minimum is not lower than the sum of the minima of both terms.

For `mc`, $\varphi = 30°$ and $\gamma B / c = 1$, Newton's method gives
1.5218, 1.4528 and 1.4338 $q_u$ at levels 0, 1 and 2. These loads are
1.2227, 1.1672 and 1.1520 times $q_u^\gamma$, i.e. they lie above the
conservative estimate, as expected. The peaks of IMPL-EX are 1.4973 and
1.4464 $q_u$ at levels 0 and 1. The derivatives of the limit load with
respect to $\varphi$ are 258.8, 245.7 and 242.1 per radian, and they
decrease with the refinement by 5 % and 1.5 %. These results are
reproduced by the commands

```
python verification/footing.py 30 1 mc rough newton 30 1
python verification/footing.py 30 1 mc rough implex 30 1
```

where the last two arguments are the dilatancy angle $\psi$ in degrees
and $\gamma B / c$.

### Non-associated flow

With the dilatancy angle $\psi = 0$, Newton's method fails to converge
near the limit, and the footing is computed by IMPL-EX only (`mc`,
$\varphi = 30°$, weightless). The load has no plateau. It peaks and
softens as the mechanism forms, with peaks of 0.9132 and 0.8997 $q_u$ at
levels 0 and 1. These peaks are lower than those of associated flow, but
there is no closed-form solution to compare them with. Moreover, the
softening has no length scale, and the mechanism forms earlier, at a
lower load, on a finer mesh. These results are reproduced by the command

```
python verification/footing.py 30 1 mc rough implex 0
```

(vf-slope)=
## Factor of safety of a slope

The slope of Griffiths and Lane{footcite:p}`griffiths1999` (their
example 1) is of the height $H = 10$, inclined at 2:1 (26.6°), with the
unit weight $\gamma = 20$, the cohesion $c = 0.05 \, \gamma H$, the
friction angle $\varphi = 20°$, $E = 10^5$ and $\nu = 0.3$. The soil is
modelled by the surface of Drucker and Prager, and the foundation layer
under the slope extends to the depth $D H$ below the crest. Griffiths
and Lane consider $D = 1$, i.e. a base at the level of the toe, and they
give the factor of safety 1.4. The charts of Bishop and
Morgenstern{footcite:p}`bishop1960` give 1.38.

The factor of safety is computed by strength reduction. The weight is
applied first, in 10 steps. Then the strength is divided by the factor
$F$,

$$
c_F = \frac{c}{F}, \qquad \tan\varphi_F = \frac{\tan\varphi}{F},
$$ (vf-reduction)

which grows from 1 in adaptive steps, and the plastic law is integrated
by IMPL-EX. The factor of safety is the $F$ at the collapse detected by
{class}`~fempy.analysis.Collapse`. For associated flow, the dilatancy
angle is reduced together with $\varphi$, and for $\psi = 0$ it stays
zero. The factors of safety are as follows:

| Flow | $D$ | Elements at levels 0, 1, 2 | Level 0 | Level 1 | Level 2 |
|---|---|---|---|---|---|
| associated | 1.5 | 243, 972, 3888 | 1.3847 | 1.3770 | 1.3719 |
| associated | 1 | 144, 576, 2304 | 1.4177 | 1.3821 | 1.3789 |
| $\psi = 0$ | 1.5 | 243, 972, 3888 | 1.3621 | 1.3366 | 1.3353 |

For associated flow, the factors of safety at level 2 lie within 0.6 %
of the value of Bishop and Morgenstern, and 1.5 % ($D = 1$) and 2.0 %
($D = 1.5$) below that of Griffiths and Lane. Without dilatancy, the
slope collapses earlier, by 1.6–2.9 %. These results are reproduced by
the commands

```
python verification/slope.py 1
python verification/slope.py 1 phi 1
python verification/slope.py 1 0
```

where the first argument is the level, the second is $\psi$ in degrees
or `phi` for associated flow, and the third is $D$.

(vf-clay)=
## Footing on consolidating clay

The bearing capacity of a footing on a saturated clay depends on the
rate of loading. Under fast loading, the pore water has no time to flow,
and the clay responds undrained. Under slow loading, the excess pore
pressure dissipates, and the capacity rises to the drained one. The rate
enters through the normalized velocity

$$
V = \frac{v B}{c_v}, \qquad c_v = k \, M_{oed},
$$ (vf-velocity)

where $v$ is the rate of the settlement, $k$ is the permeability divided
by the unit weight of the water, and $M_{oed}$ is the oedometric
modulus. Finnie and Randolph{footcite:p}`finnie1994` give the response
as undrained above $V \approx 10$ and as drained below $V \approx 0.01$.

The clay is described by Biot's consolidation, with the plasticity of
Mohr and Coulomb acting on the effective stress (see [Coupled
fields](methods/coupling.md#biots-consolidation)). It has the effective
cohesion $c' = 1$, the effective friction angle $\varphi' = 25°$,
$\psi = 0$, $E = 1000 \, c'$, $\nu = 0.3$ and the buoyant weight
$\gamma' B / c' = 1$, and it is at rest at the start, with the
coefficient of the earth pressure at rest $K_0 = 1 - \sin\varphi'$. The
footing is rough and impermeable, and the mesh is that of the footing
above. The displacement is interpolated on quadrilaterals of 8 nodes and
the pressure on their corner nodes, and the plastic law is integrated by
IMPL-EX. The capacity is taken as the load at the settlement $0.1 \, B$,
and it is compared with two references computed on the same mesh:

- the undrained capacity $q_\mathrm{un}$, by total stresses, with the
  surface of Tresca and the undrained strength of the clay at rest,
  which grows with the depth{footcite:p}`davis1973`;
- the drained capacity, by effective stresses alone, which equals 3.97
  and 3.99 $q_\mathrm{un}$ at levels 0 and 1.

The capacities relative to $q_\mathrm{un}$ are as follows, on 270 and
1248 elements at levels 0 and 1:

| $V$ | Level 0 | Level 1 |
|---|---|---|
| 1000 | 1.072 | 1.048 |
| 100 | 1.088 | 1.062 |
| 10 | 1.137 | 1.115 |
| 1 | 1.359 | 1.349 |
| 0.1 | 2.260 | 2.262 |
| 0.01 | 3.576 | 3.583 |
| 0.001 | 3.941 | 3.949 |

At $V = 0.001$, the capacity reaches 99 % of the drained one. At $V =
1000$, it lies 7 % and 5 % above the undrained one. The mixed
discretization keeps the volume only on average, so that the volume, and
with it the effective mean stress and the strength, change at the edge
of the footing. Moreover, the edge drains through the surface beside it
even at a high $V$. Half of the drained gain is reached at $V_{50} =
0.0673$ and 0.0666 at levels 0 and 1, inside the range of Finnie and
Randolph. The results are reproduced by the command

```
python verification/footing_clay.py 1
```

where the argument is the level, optionally followed by the values of
$V$.

(vf-cells)=
## Size of random cells

The apparent conductivity of a cell of a random medium depends on the
size of the cell and on its boundary conditions, and it tends to the
effective conductivity as the cell grows. As in example 2 of
Wojciechowski{footcite:p}`wojciechowski2023`, let us consider a
two-phase medium of $W \times W$ square voxels of the size $d$. Each
voxel has the conductivity $k = 10$ with the probability 0.4, and $k =
1$ otherwise. The medium is cut into square windows of the side $L = 2
d, 4 d, \dots, W d$, each window is a cell, and the mean of the apparent
conductivity $(k_{xx} + k_{yy}) / 2$ over the windows of one size is
computed under the following conditions (see
[Constraints](methods/constraints.md#conditions-of-a-cell)):

- the minimal kinematic conditions, under which the mean is taken of the
  resistivities;
- the generalized conditions, whose springs have the length $\ell$, with
  $\ell / d = 1$ and $0.33$, and the self-consistent ones with $\ell /
  d = 0.33$;
- the periodic conditions, on a medium which is not periodic;
- the kinematic uniform conditions.

Since the windows of each size partition the same medium, the mean under
the kinematic uniform conditions decreases with $L$, and that under the
minimal kinematic conditions increases. Both tend to the effective
conductivity and bound it from both sides at every $L$, by the partition
theorem of Huet{footcite:p}`huet1990`. For a medium of $32 \times 32$
voxels, with the conducting fraction 0.376, the means are as follows:

| $L / d$ | Cells | Minimal | Generalized, $\ell / d = 1$ | Generalized, $\ell / d = 0.33$ | Self-consistent | Periodic | Kinematic uniform |
|---|---|---|---|---|---|---|---|
| 2 | 256 | 1.7792 | 2.9032 | 3.3090 | 3.1970 | 3.3171 | 3.9838 |
| 4 | 64 | 2.0615 | 2.7042 | 2.9812 | 2.8502 | 2.7615 | 3.3923 |
| 8 | 16 | 2.2811 | 2.6329 | 2.7830 | 2.6981 | 2.5783 | 2.9947 |
| 16 | 4 | 2.4153 | 2.6228 | 2.6967 | 2.6536 | 2.5888 | 2.7945 |
| 32 | 1 | 2.5005 | 2.6024 | 2.6384 | 2.6163 | 2.5941 | 2.6855 |

The bounds of Voigt and Reuss of this medium are 4.3838 and 1.5114. The
minimal and the kinematic uniform means are monotonic, and at every $L$
they bound the other means. The interval between them narrows from
1.78–3.98 at $L = 2 d$ to 2.50–2.69 at $L = 32 d$. The generalized means
lie between them, and they change less with $L$ for the larger $\ell$.
The same bounds hold for a medium of $16 \times 16$ voxels. The results
are reproduced by the commands

```
python verification/sve_size.py
python verification/sve_size.py 32
```

for the media of $16 \times 16$ and $32 \times 32$ voxels.

## Symbols

The symbols of this page, in addition to the [common
symbols](notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $B$, $b$ | width and half-width of a footing | |
| $c$ | cohesion | `c` of {class}`~fempy.materials.DruckerPrager` and {class}`~fempy.materials.MohrCoulomb` |
| $\varphi$ | friction angle | `phi` of {class}`~fempy.materials.DruckerPrager` and {class}`~fempy.materials.MohrCoulomb` |
| $q_\mathrm{lim}$ | limit load of a footing | |
| $q_u$ | limit load of Prandtl, Eq. {eq}`vf-prandtl` | |
| $N_c$, $N_q$ | bearing capacity factors, Eq. {eq}`vf-prandtl` | |
| $x_m$ | distance from the centre of a footing to the edge of Prandtl's mechanism at the surface | |
| $\gamma$ | unit weight of the soil | `gamma` of {func}`~fempy.geomechanics.geostatic` |
| $q_u^\gamma$ | limit load of Terzaghi's superposition, Eq. {eq}`vf-terzaghi` | |
| $N_\gamma$ | bearing capacity factor of the weight | |
| $\psi$ | dilatancy angle | `phi` of the potential `g` of {class}`~fempy.materials.Plastic` |
| $H$ | height of the slope | |
| $D$ | depth of the base below the crest, relative to $H$ | |
| $F$ | factor of safety, i.e. the factor of the strength reduction, Eq. {eq}`vf-reduction` | |
| $c_F$, $\varphi_F$ | reduced cohesion and friction angle, Eq. {eq}`vf-reduction` | |
| $V$ | normalized velocity, Eq. {eq}`vf-velocity` | |
| $v$ | rate of the settlement | |
| $c_v$ | coefficient of consolidation, Eq. {eq}`vf-velocity` | |
| $k$ | conductivity, for the clay the permeability divided by the unit weight of the water | `K` of {class}`~fempy.materials.Darcy`, `k` of {class}`~fempy.materials.Fourier` |
| $M_{oed}$ | oedometric modulus | |
| $c'$, $\varphi'$ | effective cohesion and friction angle | `c`, `phi` of {class}`~fempy.materials.MohrCoulomb` |
| $\gamma'$ | buoyant unit weight | `gamma` of {func}`~fempy.geomechanics.geostatic` |
| $K_0$ | coefficient of the earth pressure at rest | `K0` of {func}`~fempy.geomechanics.geostatic` |
| $q_\mathrm{un}$ | undrained capacity of a footing on clay | |
| $V_{50}$ | normalized velocity at half of the drained gain | |
| $W$ | number of voxels on a side of a medium | |
| $d$ | size of a voxel | |
| $L$ | side of a window, i.e. of a cell | |
| $k_{xx}$, $k_{yy}$ | components of the apparent conductivity of a cell | {func}`~fempy.homogenization.apparent` |
| $\ell$ | length of the springs of the generalized conditions | `ell` of {class}`~fempy.constraints.Generalized` |

## References

```{footbibliography}
```
