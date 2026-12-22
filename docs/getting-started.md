# Getting started

Let us consider a first analysis: a cantilever beam in plane stress,
clamped at its left end and loaded by a shear force at its right end. In
what follows, the beam is meshed, given a material, supported and
loaded, and solved. Its tip deflection is then compared with the beam
theory. Finally, the derivative of the deflection with respect to the
material parameters is taken through the whole analysis. The code blocks
of the sections, run one after another, make one script, and each block
is followed by what it prints. It is assumed that fempy is installed, as
described in [Installation](install.md).

## The mesh

The beam is $L = 10$ long and $H = 1$ high. Any consistent units may be
used. For example, with metres and meganewtons the stresses are obtained
in megapascals. The mesh of the beam is a rectangle of 20 × 2 quadratic
elements, which is made by {func}`fempy.shapes.rectangle`:

```python
from fempy import shapes

L, H = 10.0, 1.0
d = shapes.rectangle(L, H, nx=20, ny=2, etype="quad8")
print(d)
print(list(d.ngroups))
```

```text
Domain(quad8, nelem=40, ndime=2)
['left', 'right', 'bottom', 'top']
```

The result is a *domain*, i.e. an object of the class
{class}`~fempy.domain.Domain`. It holds the nodes, the elements and
their named groups. The sides of the rectangle are groups of nodes, on
which the supports and the loads are placed below. Quadratic elements
are chosen deliberately. The reasoning for this choice is as follows.
Linear elements (`"quad4"`) suffer from shear locking in bending, so
that with two of them over the height the beam would be too stiff. Other
geometries are meshed by gmsh, as described in {mod}`fempy.mesh`.

## The material

The beam is of steel, with Young's modulus $E = 200$ GPa and Poisson's
ratio $\nu = 0.3$:

```python
from fempy import materials as M

E, nu = 200e3, 0.3
law = M.Elastic(M.isotropic(E, nu))
```

The law is three-dimensional. The plane stress condition, $\sigma_{zz} =
\sigma_{yz} = \sigma_{xz} = 0$, is given to the analysis below. The
analysis then condenses the law accordingly at every point.

## The supports and the load

Let us clamp the left end of the beam and load its right end by the
shear force $P$:

```python
from fempy import Dirichlet, Load

P = 1.0
clamp = Dirichlet("left")
load = Load("right", [0.0, -P / H])
```

The constraint {class}`~fempy.constraints.Dirichlet` sets both
displacement components to zero at the nodes of the left end. The
{class}`~fempy.model.Load` is a traction on the right end, i.e. a force
per unit area of its face. Thus the traction $P / H$ over the height $H$
gives the shear force $P$. Like all quantities of a plane model, the
traction is given per unit thickness. Another thickness can be set by
{meth}`Domain.with_measure <fempy.domain.Domain.with_measure>`.

## The analysis

The domain, the law, the constraints and the loads are combined into an
{class}`~fempy.analysis.Analysis`. A step to the time $t = 1$ applies
the load at its full value:

```python
from fempy import Analysis

an = Analysis(d, law, plane="stress", constraints=[clamp], loads=[load])
an.step(1.0)
print(an.summary())
```

```text
Analysis at t = 1
  Model 'u': Domain(quad8, nelem=40, ndime=2), 330 dofs, plane stress
    law: Elastic
    quadrature: degree 5 (9 points), faces degree 3 (2 points); Load('right'):
        degree 4 (3 points)
    loads: Load('right')
    constraints: Dirichlet('left', comps=None)
  integrator: Static()
  solve: linear, constant stiffness: K assembled once per dt
  newton: ..., tol 1e-10, maxiter 20
  last step: dt 1, newton iterations 1, cuts 0
```

The summary shows what was built and how the step was solved. Since the
problem is linear, the stiffness matrix was assembled once, and the step
took a single solve. The linear solver was not specified above. In such
a case, PARDISO is used when it is installed, and SuperLU otherwise.
Nonlinear problems are solved by Newton's method, usually in several
steps, by {meth}`Analysis.run <fempy.analysis.Analysis.run>`.

## The results

The displacements are a *field*. A field is indexed like an array, and
also by the names of the groups of nodes. The tip deflection is taken as
the mean vertical displacement of the right end. Let us compare it with
the deflection of Timoshenko's beam theory, which is given by:

$$
\delta = \frac{P L^3}{3 E I} + \frac{P L}{\kappa G A},
\qquad I = \frac{H^3}{12}, \quad A = H, \quad \kappa = \frac{5}{6},
\quad G = \frac{E}{2 (1 + \nu)},
$$

Moreover, let us compare the reaction of the clamp with the load:

```python
tip = an.u["right"][:, 1].mean()
G = E / (2 * (1 + nu))
I = H**3 / 12
timoshenko = -(P * L**3 / (3 * E * I) + P * L / (5 / 6 * G * H))
print(f"tip deflection: {tip:.5e}, Timoshenko: {timoshenko:.5e}")
print(f"vertical reaction of the clamp: {clamp.reaction[:, 1].sum():.6f}")
```

```text
tip deflection: -2.00875e-02, Timoshenko: -2.01560e-02
vertical reaction of the clamp: 1.000000
```

The deflection differs from that of the beam theory by 0.3 %. The
reaction, which is kept on the constraint, balances the load. The
displacements are an *nField*, i.e. a field of values at the nodes. The
stresses and the strains, on the other hand, are *gFields*, i.e. fields
of 3 × 3 tensors at the Gauss points. The von Mises stress is a gField
of scalars:

```python
print(an.u)
print(an.stress)
print(f"largest von Mises stress: {an.mises.max():.2f}")
```

```text
nField(vshape=(2,), Domain(quad8, nelem=40, ndime=2))
gField(vshape=(3, 3), Domain(quad8, nelem=40, ndime=2))
largest von Mises stress: 52.02
```

The fields are written to a file for ParaView by {func}`fempy.io.write`:

```python
import fempy.io

fempy.io.write("beam.vtu", d, {"u": an.u, "mises": an.mises})
```

In ParaView, the mesh is deformed by the displacements with the filter
*Warp By Vector*. The von Mises stress is written as its means over the
elements, since the file format has no values at the Gauss points. The
stresses of this beam are compared with the beam theory, and plotted, in
the [cantilever example](examples/cantilever.rst).

## A derivative

The analysis is made of JAX operations. Therefore the whole of it can be
differentiated by JAX. Let us write the tip deflection as a function of
the modulus and of Poisson's ratio:

```python
import jax


def deflection(E, nu):
    law = M.Elastic(M.isotropic(E, nu))
    an = Analysis(d, law, plane="stress", constraints=[Dirichlet("left")],
                  loads=[Load("right", [0.0, -P / H])])
    an.step(1.0)
    return an.u["right"][:, 1].mean()


dE, dnu = jax.grad(deflection, argnums=(0, 1))(E, nu)
print(f"d deflection / dE: {dE:.6e}, -deflection / E: {-tip / E:.6e}")
```

```text
d deflection / dE: 1.004377e-07, -deflection / E: 1.004377e-07
```

The derivative with respect to the modulus can be checked exactly. At a
fixed Poisson's ratio the displacements are inversely proportional to
$E$, and hence $\partial \delta / \partial E = -\delta / E$. The
derivative with respect to Poisson's ratio has no such closed form.
Therefore let us check it by a central difference instead:

```python
h = 1e-3
fd = (deflection(E, nu + h) - deflection(E, nu - h)) / (2 * h)
print(f"d deflection / dnu: {dnu:.4e}, finite difference: {fd:.4e}")
```

```text
d deflection / dnu: 3.0689e-04, finite difference: 3.0689e-04
```

The two approaches differ in an important way. The finite difference
needs two more analyses for each parameter, and it is approximate. With
the step $h = 10^{-3}$ it agrees with the derivative to about six
digits, and other steps give fewer. A larger step increases the
truncation error, which grows with $h^2$. A smaller step, on the other
hand, increases the round-off error of the solutions, which grows with
$1/h$. The derivatives of {func}`jax.grad`, in contrast, are exact.
Moreover, they are taken in the reverse mode. In this mode all the
derivatives are obtained together, at a cost of about one more analysis,
whatever their number. This is due to the fact that the adjoint solve
reuses the factorization of the stiffness matrix. The same holds for
nonlinear laws and for whole histories of steps. For example, the
deflection of a plastic beam after several load steps can be
differentiated with respect to the yield stress. Derivatives in the
forward mode are given by {func}`jax.jvp` and {func}`jax.jacfwd`.

## Where next

The following pages are recommended for further reading.

- The [examples](examples/index.rst) explain single problems step by
  step, e.g. [plasticity](examples/plasticity.rst) in load steps, the
  limit load of a [footing](examples/footing.rst) and its derivative,
  and the dynamics of a [pavement](examples/fwd.rst) under a falling
  weight.
- The [user guide](guide/index.md) describes how to build models, run
  analyses, take derivatives and keep the results.
- The module {mod}`fempy.application` turns a model into a function of
  named parameters. It provides sampling studies, least-squares fits and
  measures of identifiability.

Finally, it should be noted that JAX compiles each new program before it
runs it. The compilation takes most of the time of a small analysis.
Calling {func}`fempy.compilation_cache` at the start of a script keeps
the compiled programs on disk, so that the next runs of the script skip
most of the compilation.
