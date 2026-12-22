# Coupled fields

Many problems involve several fields that act on each other. A
temperature expands a solid, a pore pressure carries a part of its load,
and a frozen pore water stiffens a soil. In fempy such problems are made
of the physics models of single fields, joined by the names of the
fields into a {class}`~fempy.coupling.Coupled` model. In what follows,
it is shown first how one field acts on another, by *effects* and by
laws that read other fields. Then a field is prescribed instead of
solved, and the thermal stress of a clamped bar is computed. Finally,
the fields that depend on each other are solved together, either in turn
or as one system, on the example of the consolidation of a soil.

## Effects and laws of other fields

The fields act on each other in two ways. First, the laws and the
coefficients of one physics may depend on another field. They are then
written as an {class}`~fempy.materials.of`, which reads the field by its
name, e.g. "T" of a temperature, or a quantity derived from it, e.g.
"T.grad" or "u.strain". Second, an *effect* adds a term to one physics
that depends on another field. The effects of {mod}`fempy.coupling` are:

- {class}`~fempy.coupling.ThermalExpansion` and
  {class}`~fempy.coupling.HygroExpansion`, the strain of a solid by a
  change of the temperature or the moisture;
- {class}`~fempy.coupling.EffectiveStress`, the pore pressure in the
  total stress of a solid;
- {class}`~fempy.coupling.BiotStorage`, the volume change of the solid
  in the balance of the pore fluid;
- {class}`~fempy.coupling.Content`, any other term of a stored quantity;
- {class}`~fempy.coupling.InitialStress`, the stress of a solid at the
  start.

The parameters of the effects, e.g. the expansion coefficient `alpha`
and the reference temperature `T0`, are entries of the
{class}`~fempy.materials.Material` of each element group, next to its
laws. The same material is thus usually given to all the physics. The
effects of freezing pores are in {mod}`fempy.freezing`. The equations of
all of them are given on the theory page [Coupled
fields](../theory/methods/coupling.md).

## A prescribed field

A field of a coupled model is either solved, by its model, or
prescribed: an nField, a number, or a function of time that returns one
of those, e.g. a measured temperature. Let us consider a steel bar, 1 m
long, held at both ends, whose temperature rises uniformly from 20 °C to
70 °C. Its modulus falls with the temperature by 0.2 % per degree:

```python
from fempy import (Analysis, Coupled, Dirichlet, Material, Mechanics,
                   ThermalExpansion, of, shapes)
from fempy import materials as M


def softening(T, E0):
    return M.Elastic(M.isotropic(E0 * (1.0 - 0.002 * (T - 20.0)), 0.3))


def temperature(t):
    return 20.0 + 50.0 * t


d = shapes.rectangle(1.0, 0.1, nx=10, ny=1, etype="quad8")
steel = Material(solid=of("T", softening, 200e9), alpha=1.2e-5, T0=20.0)
mech = Mechanics(d, steel, plane="stress",
                 constraints=[Dirichlet("left", comps=0),
                              Dirichlet("right", comps=0),
                              Dirichlet("bottom", comps=1)])
bar = Coupled({"T": temperature, "u": mech}, effects=[ThermalExpansion()])
an = Analysis(bar)
results = an.run([0.5, 1.0], record={
    "sxx": lambda an: an["u"].stress[..., 0, 0].mean()})
print(an)
print([round(float(s) / 1e6, 3) for s in results["sxx"]])
```

```text
Analysis(Coupled({u: Mechanics, T: prescribed}), t=1)
[-57.0, -108.0]
```

The law of the steel is an `of` of the temperature, and its modulus `E0`
is given as an argument of `of`, so that it can be traced, e.g. for a
derivative with respect to it. The function `softening` is defined once,
at the level of the script, since another function would be compiled
again. `Analysis(bar)` returns a
{class}`~fempy.coupling.CoupledAnalysis`. It holds an analysis for each
solved field, `an["u"]`, with its solution, its results and its model.
The bar cannot expand, so that its stress is $\sigma = -E(T) \, \alpha
\, (T - T_0)$. At $t = 0.5$ this gives $-0.95 \cdot 200 \cdot 10^9 \cdot
1.2 \cdot 10^{-5} \cdot 25 = -57$ MPa, and at $t = 1$ it gives $-108$
MPa.

When a temperature is solved instead, by a {class}`~fempy.model.Heat`
model, and it is not affected by the displacement, each step solves the
temperature first and then the displacement, once. Such a step is exact.
An example of a plate heated at its sides is given in the overview of
{mod}`fempy.coupling`. The fields that a single model reads may also be
given to it directly, by {meth}`Model.with_fields
<fempy.model.Model.with_fields>`, and its effects by
{meth}`Model.with_effects <fempy.model.Model.with_effects>`.

## Fields that depend on each other

In the consolidation of a soil, the pore pressure and the displacement
depend on each other. The pore pressure acts in the total stress of the
soil skeleton, by {class}`~fempy.coupling.EffectiveStress`. The volume
change of the skeleton, in turn, drives the flow of the pore water, by
{class}`~fempy.coupling.BiotStorage`. Let us consider a column of soil,
1 m high, loaded at its top by a pressure of 10 kPa, and drained at the
top only. By Terzaghi's theory, half of the final settlement $q H / M$
takes place by the time $t_{50} = 0.197 H^2 / c_v$, with the oedometric
modulus $M$ and the coefficient of consolidation $c_v = k M$:

```python
from fempy import BiotStorage, EffectiveStress, Flow, Load

E, nu, k, q = 1000.0, 0.25, 1e-3, 10.0
Moed = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
t50 = 0.197 / (k * Moed)
c = shapes.rectangle(0.1, 1.0, nx=1, ny=10, etype="quad8")
soil = Material(solid=M.Elastic(M.isotropic(E, nu)), flow=M.Darcy(k),
                biot=1.0)


def column(scheme):
    flow = Flow(c, soil, constraints=[Dirichlet("top", 0.0)])
    mech = Mechanics(c, soil, loads=[Load("top", [0.0, -q])],
                     constraints=[Dirichlet("left", comps=0),
                                  Dirichlet("right", comps=0),
                                  Dirichlet("bottom", comps=1)])
    staggered = scheme == "staggered"
    return Coupled({"p": flow, "u": mech}, scheme=scheme,
                   effects=[BiotStorage(fixed_stress=staggered),
                            EffectiveStress()])


record = {"settlement": lambda an: -an["u"].u["top"][:, 1].mean(),
          "p_bottom": lambda an: an["p"].u["bottom"].mean()}
times = [t50 * i / 20 for i in range(1, 21)]
an = Analysis(column("staggered"), integrator={"p": "bdf2", "u": "static"})
results = an.run(times, record=record)
print(round(float(results["settlement"][-1] / (q / Moed)), 3))
print(round(float(results["p_bottom"][0]), 3), an.sweeps)
```

```text
0.5
9.999 14
```

The settlement at $t_{50}$ is half of the final one, as expected. At the
first step the pore pressure at the bottom is nearly the whole load,
since the water has had no time to flow out. The fields form a cycle,
which is solved by one of two schemes:

- "staggered", the default: the fields are solved in turn, each with the
  last values of the others, and these *sweeps* are repeated until no
  field changes. Each solution is small and may have its own integrator,
  e.g. BDF for the pressure and statics for the displacement, as above.
  Here the last step took 14 sweeps. Consolidation needs the
  fixed-stress split of `BiotStorage` to converge;
- "monolithic": the fields of the cycle are solved as one system, with
  the derivatives of each physics by the other fields. It needs no
  sweeps and converges for strong coupling. The fields share one
  integrator, which cannot be one of dynamics.

The same column solved as one system gives the same settlement, without
sweeps:

```python
an = Analysis(column("monolithic"), integrator="bdf2")
results = an.run(times, record=record)
print(round(float(results["settlement"][-1] / (q / Moed)), 3), an.sweeps)
```

```text
0.5 0
```

The summary of a coupled analysis shows the order of the fields, the
cycles and how each block is solved:

```python
print(an.summary().splitlines()[2])
print(an.summary().splitlines()[3])
```

```text
  order: (p, u)
  block (p, u): one system
```

## Results and derivatives

The results of a coupled analysis are read by the names of the fields:
`an["u"].stress`, or `an.field("u.stress")` and `an.field("p.flux")`, as
they are named in a record. A coupled analysis is run, advanced,
monitored, written and saved as an analysis of one field, as described
in [Models and analyses](models.md), [Results in files](files.md) and
[Monitoring, checkpoints and restarts](monitoring.md).

Derivatives by JAX pass through coupled steps solved in order and
through the monolithic scheme. Through the sweeps of the staggered
scheme they are not supported, so that a cycle that is differentiated is
solved as one system (see [Derivatives](derivatives.md)).

## See also

- {mod}`fempy.coupling` and {mod}`fempy.freezing` in the API reference.
- [Coupled fields](../theory/methods/coupling.md) and
  [Freezing](../theory/laws/freezing.md) on the theory pages.
- The verification study of a [footing on consolidating
  clay](../theory/verification.md#footing-on-consolidating-clay): the
  bearing capacity of a footing on a consolidating clay, from undrained
  under fast loading to drained under slow loading.
