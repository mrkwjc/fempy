# Models and analyses

A *model* says what is solved: a domain, the physics of its field, the
laws of its materials, the constraints and the loads. An *analysis* says
how it is solved: it drives the model through steps of time, keeps the
solution and the state of the materials from one step to the next, and
records the results. In what follows, the materials and the physics are
described first. Then the constraints and the loads are placed on a
domain, and a model is solved once. Finally, analyses are run in load
steps, in time steps of a transient problem and in dynamics, and the
options of the solution are described.

## Laws and materials

A *law* gives the response of a material at a point. A solid law gives
the stress of the strain, and a diffusion law the flux of the gradient
of a potential, both together with the internal variables of the
material, its *state*. The built-in laws are in {mod}`fempy.materials`,
which is imported as `M` below. Let us consider an elastic-plastic
steel, with von Mises plasticity, and an elastic aluminium:

```python
from fempy import Material
from fempy import materials as M

steel = Material(solid=M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0)),
                 rho=7.85e-9)
aluminium = Material(solid=M.Elastic(M.isotropic(70e3, 0.33)), rho=2.7e-9)
print(steel)
```

```text
Material(rho=7.85e-09, solid=Plastic)
```

The units are millimetres, newtons and seconds, so that the stresses are
in megapascals and the density in tonnes per cubic millimetre. A
{class}`~fempy.materials.Material` holds the laws of a substance, one
for each physics (`solid`, `heat`, `flow`, `diffusion`), and the
parameters that the physics share, e.g. the density `rho`. Each physics
takes from it what it needs. A law alone may be given instead of a
material where nothing else is needed, as in [Getting
started](../getting-started.md).

The stiffness tensors are 3 × 3 × 3 × 3 arrays, built by
{func}`~fempy.materials.isotropic`,
{func}`~fempy.materials.transversely_isotropic` or
{func}`~fempy.materials.orthotropic`. The solid laws are always
three-dimensional. The equations of the built-in laws are given on the
theory pages, e.g. [Elasticity](../theory/laws/elasticity.md) and
[Plasticity](../theory/laws/plasticity.md). A law whose parameters
depend on the position, the time or another field is given by an
{class}`~fempy.materials.of`, e.g. a conductivity of the temperature,
`M.of("T", lambda T: M.Fourier(1.2 + 0.002 * T))`. New laws are
subclasses of {class}`~fempy.materials.Solid` or
{class}`~fempy.materials.Diffusive`, which give only the stress (or the
flux) and the new state. Their tangents are derived by automatic
differentiation (see [Extending fempy](extending.md)).

## Physics

The class of a model sets the physics of its field:

- {class}`~fempy.model.Mechanics` (or {class}`~fempy.model.Model`): the
  displacement of a solid, named "u";
- {class}`~fempy.model.Heat`: the temperature, "T", under Fourier's law;
- {class}`~fempy.model.Flow`: the pore pressure, "p", under Darcy's law;
- {class}`~fempy.model.Diffusion`: the concentration, "c", under Fick's
  law.

The materials are given by element groups, in a dict that covers all the
elements once. Let us take the plate of [Domains, elements and
fields](domains.md) on a finer mesh, half of steel and half of
aluminium:

```python
from fempy import Dirichlet, Mechanics, shapes

d = shapes.rectangle(2.0, 1.0, nx=8, ny=4, etype="quad8")
d = d.with_groups(egroups={"steel": d.xe[:, 0] < 1.0,
                           "aluminium": d.xe[:, 0] > 1.0})
pull = Dirichlet("right", 0.01, comps=0, amplitude=lambda t: t)
plate = Mechanics(d, {"steel": steel, "aluminium": aluminium},
                  constraints=[Dirichlet("left", comps=0),
                               Dirichlet("bottom", comps=1), pull])
```

A solid on a plane domain is in plane strain by default. Plane stress is
chosen by `plane="stress"`, and generalized plane strain by
`plane="generalized"` or by an {class}`~fempy.model.OutOfPlane` with its
axial force and bending moments. An axisymmetric solid is given by
`axisymmetric=True`, with the coordinates $(r, z)$ and the axis at $r =
0$. Bodies other than continua of these four physics, e.g. a
hyperelastic solid at large strains, are given to a
{class}`~fempy.model.Model` by a kernel of their energy density or weak
form ({func}`~fempy.assembly.energy`, {func}`~fempy.assembly.weak`).

## Constraints

The constraints of the plate above are three
{class}`~fempy.constraints.Dirichlet` conditions, i.e. values prescribed
at nodes. Rollers hold the left side in x and the bottom side in y, so
that the plate may contract freely. The right side is pulled in x by a
displacement of 0.01, scaled in time by its *amplitude*. In static
problems the time $t$ is a load parameter, so that the pull grows from
zero at $t = 0$ to 0.01 at $t = 1$. An amplitude is a function of time,
a constant or a table `(times, values)`, linear between its points (see
{func}`~fempy.model.amplitude`).

The nodes of a constraint are given by the name of a group, by node
numbers, by a mask or by a domain, e.g. `d.boundary["left"]`. The
components are chosen by `comps`, and the values may be a function of
the coordinates of the nodes. The other constraints of
{mod}`fempy.constraints` tie the nodes of two groups
({class}`~fempy.constraints.Tie`, {class}`~fempy.constraints.Periodic`,
also rotated by a {class}`~fempy.constraints.Rotation`), enforce
equations by Lagrange multipliers
({class}`~fempy.constraints.Lagrange`), or drive a cell of
homogenization by its macroscopic gradient
({class}`~fempy.constraints.Macro`). Their equations are given on the
theory page [Constraints](../theory/methods/constraints.md).

## Loads

The loads are given in the `loads` of a model. A
{class}`~fempy.model.Load` acts on a domain or on a part of its
boundary, named by a face group:

```python
from fempy import Gravity, Load

traction = Load("top", [0.0, -1.0], amplitude=([0.0, 1.0], [0.0, 2.0]))
pressure = Load(d.boundary["right"], -5.0 * d.boundary["right"].normal)
weight = Gravity(9810.0)
```

The traction on the top side grows from 0 to 2 by the time 1. The
pressure of 5 acts against the outer normal of the right side, and
{class}`~fempy.model.Gravity` is the weight of the density of each
group, here in millimetres per square second. The boundary terms of the
scalar fields are {class}`~fempy.model.Convection` and, for heat,
{class}`~fempy.model.Radiation`. A sink in the volume is given by
{class}`~fempy.model.Reaction`. The boundary terms of solids are elastic
supports, {class}`~fempy.model.Springs`, and dashpots,
{class}`~fempy.model.Dashpot` and {func}`~fempy.model.absorbing`.

## One solve

A linear model is solved once by {meth}`Model.solve
<fempy.model.Model.solve>`, which returns the solution. For the plate
under the pressure of 5 alone, with the steel still elastic, the right
side moves by about $5 \cdot 1 / 200000 + 5 \cdot 1 / 70000$ in plane
stress, and somewhat less in plane strain:

```python
elastic = {"steel": Material(solid=M.Elastic(M.isotropic(200e3, 0.3)),
                             rho=7.85e-9),
           "aluminium": aluminium}
m = Mechanics(d, elastic, loads=[pressure],
              constraints=[Dirichlet("left", comps=0),
                           Dirichlet("bottom", comps=1)])
u = m.solve()
print(u)
print(round(float(u["right"][:, 0].mean()), 7))
```

```text
nField(vshape=(2,), Domain(quad8, nelem=32, ndime=2))
-8.54e-05
```

The results at the Gauss points follow from the solution and the state
of the materials by {meth}`Model.field <fempy.model.Model.field>`, e.g.
`m.field("stress", u, m.initial_state())`. A model keeps no state, so
that a later solve of laws with internal variables needs the state given
by {meth}`Model.update <fempy.model.Model.update>`. An analysis does
this by itself, and it is the usual way for such laws, for loads that
change in time and for any problem with rates.

## Analyses in load steps

An {class}`~fempy.analysis.Analysis` solves a model step by step, by
Newton's method, starting each step from the last converged solution and
state. {meth}`Analysis.run <fempy.analysis.Analysis.run>` steps through
a list of times. Let us pull the plate of steel and aluminium in five
steps and record, after each of them, the force on the right side and
the equivalent plastic strain `kappa` of the steel:

```python
from fempy import Analysis

an = Analysis(plate)
results = an.run([0.2, 0.4, 0.6, 0.8, 1.0], record={
    "F": lambda an: an.reaction["right"][:, 0].sum(),
    "kappa": None})
print([round(float(F), 1) for F in results["F"]])
print(round(float(results["kappa"][-1].max()), 5))
print(an.iterations, an.cuts)
```

```text
[117.3, 234.1, 285.8, 292.5, 295.8]
0.01441
7 0
```

The force grows linearly until the steel yields, and then it levels off.
A record is a dict of names and functions of the analysis, or of `None`
for the results of {meth}`Analysis.field
<fempy.analysis.Analysis.field>` of that name. The results by name are
the solution `"u"` and its rates, `"reaction"`, `"stress"`, `"strain"`,
`"mises"`, the fluxes of the scalar fields and the entries of the
material state, e.g. `"kappa"`. The last step took seven Newton
iterations and was not cut. A step that does not converge is cut in
half, up to `cutback` times, before a
{class}`~fempy.solvers.ConvergenceError` is raised.

An analysis starts from the zero state of the materials, unless other
initial values of its entries are given by name, e.g. `Analysis(plate,
state={"plastic_strain": eps0})`. Each value is a number, an array of
the shape of the entry or a field, and the other entries remain zero
(see {meth}`Model.initial_state <fempy.model.Model.initial_state>`). An
entry that a law computes from the others at each step is set through
them, e.g. the damage of {class}`~fempy.materials.Damage` through
`kappa`. In a coupled analysis the names are prefixed by the field, e.g.
`state={"T.ice": 1.0}`. Like the other inputs, the initial values can be
differentiated.

{meth}`Analysis.advance <fempy.analysis.Analysis.advance>` takes steps
of adaptive length instead. After a step that converged easily, the next
step is longer by the factor `grow`:

```python
an = Analysis(plate)
an.advance(1.0, dt=0.1)
print([round(t, 4) for t in an.times], an.ended)
```

```text
[0.1, 0.25, 0.475, 0.8125, 1.0] end
```

An advance may also end early, by a function `stop(analysis)`, e.g.
{class}`~fempy.analysis.Collapse` at the onset of a mechanism, or at a
step that fails with `on_failure="stop"`, e.g. to find a limit load
under load control. Its `ended` says why it ended. {meth}`Analysis.step
<fempy.analysis.Analysis.step>` takes a single step, in a loop of the
user's own. The summary of an analysis shows what was built and how a
step is solved:

```python
print(an.summary())
```

```text
Analysis at t = 1
  Mechanics 'u': Domain(quad8, nelem=32, ndime=2), 242 dofs
    group 'steel' (16 elements): Plastic(Mises)
    group 'aluminium' (16 elements): Elastic
    quadrature: degree 5 (9 points), faces degree 3 (2 points)
    constraints: Dirichlet('left', comps=0), Dirichlet('bottom', comps=1),
        Dirichlet('right', comps=0)
  integrator: Static()
  solve: nonlinear, newton iterations (not linear: group 'steel':
      Plastic(Mises) has internal variables (plastic_strain, kappa, backstress;
      Implex of it: linear))
  newton: ..., tol 1e-10, maxiter 20
  last step: dt 0.1875, newton iterations 7, cuts 0
```

A model is also checked by eye before it is solved. {meth}`Model.preview
<fempy.model.Model.preview>` shows its domain in the window of gmsh,
with the element groups, the moduli of the materials at the initial
state and the number of fixed components at each node, and
{meth}`Analysis.preview <fempy.analysis.Analysis.preview>` shows the
recorded results at all the recorded times:

```{code-block} python
plate.preview()      # groups, moduli and constraints
an.preview()         # the recorded results, step by step
```

Both need gmsh with its graphical interface and a display.

## Transient problems

A model with damping or storage, e.g. the heat capacity, is integrated
in time by backward differentiation formulas,
{class}`~fempy.analysis.BDF`. Let us consider a concrete wall, 0.2 m
thick, at 20 °C at the start. Its left face is heated to 60 °C at once,
and its right face gives heat to the air at 20 °C by convection, with
the film coefficient 10 W/(m² K). The units are now metres, seconds,
watts and degrees Celsius:

```python
from fempy import Convection, Heat, nField

w = shapes.rectangle(0.2, 0.05, nx=20, ny=1, etype="quad8")
concrete = Material(heat=M.Fourier(1.5), rho=2400.0, c=900.0)
wall = Heat(w, concrete, constraints=[Dirichlet("left", 60.0)],
            loads=[Convection("right", h=10.0, T_inf=20.0)])
an = Analysis(wall, u=nField(w, 20.0))
hours = [3600.0 * i for i in range(1, 25)]
results = an.run(hours, record={"T": lambda an: an.u["right"].mean()})
print([round(float(T), 2) for T in results["T"][5::6]])
```

```text
[31.32, 35.83, 36.85, 37.08]
```

The initial temperature is given by `u`. The integrator was not given,
so it was chosen at the first step: BDF of the first order, since the
model has a heat capacity, $\rho c$. The temperature of the right face
tends to that of the steady state, in which the same flux passes through
the wall and the air film,

$$
T = T_\infty + \frac{T_0 - T_\infty}{1 + h L / k} = 20 + \frac{40}{1 + 10 \cdot 0.2 / 1.5} = 37.14.
$$

Since all the laws are linear, the matrix of the system was assembled
and factorized once, and the 24 steps were compiled into one program.
The way in which a step is solved is chosen from the model, and the
summary names it.

## Dynamics

A model with a density is integrated with inertia by
{class}`~fempy.analysis.Newmark` or
{class}`~fempy.analysis.GeneralizedAlpha`. Let us consider a steel
cantilever, 1 m long and 0.1 m high, loaded at once at its tip. The
dynamic deflection then swings about the static one, up to nearly twice
as much, after half a period of the first mode of bending:

```python
import numpy as np
from fempy import Newmark

b = shapes.rectangle(1.0, 0.1, nx=20, ny=2, etype="quad8")
steel = Material(solid=M.Elastic(M.isotropic(200e9, 0.3)), rho=7850.0)


def cantilever():
    return Mechanics(b, steel, plane="stress", constraints=[Dirichlet("left")],
                     loads=[Load("right", [0.0, -1e5])])


static = Analysis(cantilever()).step(1.0).u["right"][:, 1].mean()
an = Analysis(cantilever(), integrator=Newmark())
times = [1e-4 * (i + 1) for i in range(150)]
results = an.run(times, record={"tip": lambda an: an.u["right"][:, 1].mean()})
tip = np.array(results["tip"])
i = tip.argmin()
print(f"peak / static: {tip[i] / static:.3f} at t = {times[i]:.4f}")
```

```text
peak / static: 1.948 at t = 0.0061
```

The peak is reached at 6.1 ms, half of the period of the first mode,
$f_1 = (1.875^2 / 2 \pi) \sqrt{E I / (\rho A L^4)} = 81.5$ Hz, of the
beam theory. Newmark's average acceleration does not damp the
oscillation. {class}`~fempy.analysis.GeneralizedAlpha` damps the high
frequencies, by its spectral radius `rho_inf`, and Rayleigh damping is
given to a model by `rayleigh=(alpha, beta)`. The integrators and the
damping are described on the theory page [Time
integration](../theory/methods/time-integration.md).

## Options of the solution

The options of the solution are given to the analysis:

- `solver` is the linear solver: "auto" (PARDISO if it is installed,
  else SuperLU), "pardiso", "scipy", "cudss" on a GPU, or the iterative
  "amg", "cg" and "cg-amg" for large problems in three dimensions (see
  {mod}`fempy.solvers` and the theory page [Linear
  solvers](../theory/methods/linear-solvers.md));
- `tol` and `maxiter` are the tolerance of Newton's method, relative to
  the forces of the model, and the largest number of its iterations in a
  step;
- `cutback` is the number of halvings of a step that does not converge;
- `linesearch` halves Newton steps that do not reduce the residual, e.g.
  near a limit load;
- `verbose=True` prints the iterations and the cuts.

The convergence and the line search are described on the theory page
[Nonlinear solution](../theory/methods/nonlinear-solution.md). A model
of several fields, e.g. of a temperature and a displacement, is solved
by the same analysis, as described in [Coupled fields](coupled.md).

## See also

- {mod}`fempy.model`, {mod}`fempy.analysis`, {mod}`fempy.materials` and
  {mod}`fempy.constraints` in the API reference.
- The examples of [plasticity](../examples/plasticity.rst) in load
  steps, of a [footing](../examples/footing.rst) up to its limit load,
  and of a [pavement](../examples/fwd.rst) in dynamics.
