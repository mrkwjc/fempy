# Derivatives

An analysis in fempy is made of JAX operations, through all its steps
and the state of its materials. Thus a function that builds an analysis
from its parameters, runs it and returns a result can be differentiated
by the transformations of JAX. The derivatives are exact, i.e. those of
the discrete problem that fempy solves, to the tolerance of Newton's
method. They are taken with respect to the parameters of the laws, the
loads, the prescribed values, the coefficients of the damping and the
coordinates of the nodes. In what follows, such a function is written
first, and it is differentiated in the reverse and in the forward mode.
Then the derivatives with respect to the geometry are taken. Finally,
the rules for writing differentiable functions are given, and the choice
of the mode is discussed. The derivation and the costs are given on the
theory page [Derivatives of analyses](../theory/methods/derivatives.md).

## A function of the parameters

Let us consider a bar of an elastic-plastic material, 1 long and 0.1
high, stretched by a displacement of its right end in four steps. The
force on that end is a function of Young's modulus $E$, of the yield
stress $\sigma_y$ and of the final displacement $u$:

```python
import jax
import jax.numpy as jnp
from fempy import Analysis, Dirichlet, shapes
from fempy import materials as M

d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
times = [0.25, 0.5, 0.75, 1.0]


def ramp(t):
    return t


def pull(an):
    return an.reaction["right"][:, 0].sum()


def force(E, sy, u):
    law = M.Plastic(M.isotropic(E, 0.3), M.Mises(sy))
    an = Analysis(d, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("right", u, comps=0, amplitude=ramp)])
    results = an.run(times, record={"P": pull})
    return jnp.stack(results["P"])


p = (200e3, 250.0, 0.004)
print(force(*p).round(4))
```

```text
[21.978  28.5827 28.7872 28.8453]
```

The bar is elastic in the first step and yields in the second one. Its
force then tends to the limit of a bar in plane strain, $0.1 \cdot 2
\sigma_y / \sqrt{3} = 28.87$.

## Reverse and forward mode

{func}`jax.grad` gives the gradient of a scalar result with respect to
the arguments chosen by `argnums`, by default the first one, in the
*reverse mode*. Let us take the gradient of the last force:

```python
def last(E, sy, u):
    return force(E, sy, u)[-1]


grad = jax.grad(last, argnums=(0, 1, 2))(*p)
print([f"{g:.6e}" for g in grad])
```

```text
['4.603131e-07', '1.150131e-01', '2.301565e+01']
```

The derivative with respect to the yield stress, 0.1150, is close to
that of the limit force, $0.1 \cdot 2 / \sqrt{3} = 0.1155$, since nearly
all of the bar is plastic. {func}`jax.jacfwd` gives the derivatives of
all the components of a result, here of the forces at all the steps, in
the *forward mode*:

```python
J = jax.jacfwd(force, argnums=(0, 1, 2))(*p)
print([f"{x:.4e}" for x in J[0]])
print(J[1].round(6))
```

```text
['1.0989e-04', '3.0774e-06', '1.2688e-06', '4.6031e-07']
[0.       0.111869 0.114134 0.115013]
```

In the first step the bar is elastic, so that its force is proportional
to $E$ and does not depend on $\sigma_y$. Its derivative with respect to
$E$ is thus the force divided by $E$, $21.978 / 200000 = 1.0989 \cdot
10^{-4}$. The derivatives of the last step agree with the gradient
above.

The two modes differ in their costs. The forward mode carries one
tangent of the solution for each parameter, i.e. for each direction,
through the steps. All the directions are solved together with the kept
factorization, so that in nonlinear steps a few of them cost about as
much as one. The reverse mode runs the analysis and then goes back
through its steps once for each component of the result, keeping the
steps in memory. Therefore the forward mode is cheaper when there are
fewer parameters than components of the result, e.g. a history of forces
of a few material parameters. The reverse mode pays off for a scalar of
many parameters, e.g. a misfit or a design objective of a field of
properties. An iterative solver, e.g. "cg", has no factorization to
share. Each direction then needs a solve of its own in each step, and
the reverse mode is usually cheaper already for a scalar of a few
parameters. The costs of both modes, measured as multiples of a plain
run, are given on the theory page in [Cost of the
derivatives](../theory/methods/derivatives.md#cost-of-the-derivatives).
Directional derivatives are given by {func}`jax.jvp` and products with
the transposed Jacobian by {func}`jax.vjp`.

## Derivatives with respect to the geometry

The coordinates of the nodes are traced in the same way. A parameter
that moves the nodes, e.g. a thickness, a depth or the size of a hole,
is differentiated when the mesh is moved by it inside the function, by
`d.replace(coors=...)`. Let us take the cantilever of [Getting
started](../getting-started.md), and differentiate its tip deflection
with respect to its height $H$, under a constant shear force of 1:

```python
from fempy import Load

beam = shapes.rectangle(10.0, 1.0, nx=20, ny=2, etype="quad8")
steel = M.Elastic(M.isotropic(200e3, 0.3))


def tip(H):
    x = beam.x.data
    moved = beam.replace(coors=jnp.stack([x[:, 0], H * x[:, 1]], axis=1))
    an = Analysis(moved, steel, plane="stress",
                  constraints=[Dirichlet("left")],
                  loads=[Load("right", [0.0, -1.0 / H])])
    return an.step(1.0).u["right"][:, 1].mean()


value, slope = jax.value_and_grad(tip)(1.0)
h = 1e-4
print(f"{slope:.6e} {(tip(1.0 + h) - tip(1.0 - h)) / (2 * h):.6e}")
```

```text
5.998919e-02 5.998919e-02
```

The derivative agrees with the central difference to six digits.
Timoshenko's beam theory gives the deflection $\delta = 4 P L^3 / (E
H^3) + P L / (\kappa G H)$. The derivative of $u_y = -\delta$ is thus
$12 P L^3 / (E H^4) + P L / (\kappa G H^2) = 0.0602$, which differs by
0.3 %, as the deflections themselves do. The mesh keeps its
connectivity, so that the derivative is that of the nodes moved
continuously with the parameter. The loads move with the mesh as well,
here the traction $1/H$ on the right side of the height $H$.

## Writing differentiable functions

The transformations of JAX trace the function: they call it with
abstract values, which stand for any numbers, and record its operations.
A few rules follow from this:

- The parameters must reach the model through the arguments of its
  parts, e.g. of the laws, the loads, the constraints or the
  coordinates. A value that is converted to a Python number, e.g. by
  `float()`, or to a NumPy array, cannot be traced, and JAX raises an
  error.
- The functions given to the model, e.g. the amplitudes, the functions
  of an {class}`~fempy.materials.of` and the record functions, are
  static. They are best defined once, at the level of the script, like
  `ramp` and `pull` above. Another function object compiles the model
  again. The parameters of an `of` are given as its further arguments,
  e.g. `of("T", softening, E0)`, rather than in the closure of its
  function.
- A record function must read the analysis that it is given. A run of
  equal linear steps is compiled into one program, in which the analysis
  is that of the step, not that of the script.
- The lengths of the steps are not differentiated. The step cuts and the
  steps of {meth}`Analysis.advance <fempy.analysis.Analysis.advance>`
  are decided by the run from its iterations, and the derivatives are
  those of the steps that it took.

The results of inelastic analyses are only piecewise smooth. A Gauss
point that starts to yield in a step changes the branch of its law, and
the derivative of its stress jumps there. The derivative returned is
that of the branches taken by the run. For this reason the derivatives
are better checked by central differences with several step sizes, as
described in [Smoothness of the
results](../theory/methods/derivatives.md#smoothness-of-the-results).

## Derivatives of applications

The functions above have to be written anew for each result and each set
of parameters. An {class}`~fempy.application.Application` names the
parameters and the outputs of a model once. Its methods then give the
derivatives of any output with respect to any parameters, in either
mode, also at many points at once, and fit the parameters to data (see
[Applications and studies](applications.md)). The second derivatives are
taken by nesting the transformations, e.g. `jax.jacfwd(jax.grad(f))`.

## See also

- [Derivatives of analyses](../theory/methods/derivatives.md) on the
  theory pages: the derivatives of a step and of a history, their costs
  and their smoothness.
- The examples of a [footing](../examples/footing.rst), whose limit load
  is differentiated with respect to the strength of the soil, and of the
  [plasticity](../examples/plasticity.rst) of a thick-walled cylinder.
- {func}`fempy.compilation_cache`, which keeps the compiled programs on
  disk between the runs of a script.
