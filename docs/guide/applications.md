# Applications and studies

A calibration, a sensitivity study or a design needs a model as a
function: chosen numbers go in, chosen results come out, and the rest is
fixed. In fempy such a function is an *application*, a subclass of
{class}`~fempy.application.Application`. It names its *parameters*, e.g.
material constants or loads, with their bounds, and its *outputs*, e.g.
a force at each step or the work of a whole run. In this form a model is
run at any values of the parameters, differentiated with respect to
them, fitted to measurements and sampled. In what follows, an
application is written first, and it is run and differentiated. Then its
parameters are fitted to data, and the quality of the fit is assessed.
Finally, the parameters are sampled by a study, which stores its runs.

## An application

Let us consider a test of tension on a steel strip, 100 mm long and 10
mm wide, in plane strain. The strip is elastic-plastic, with Young's
modulus $E$, the yield stress $\sigma_y$ and the linear hardening $H$.
It is stretched by 1 mm in ten steps, and the force is measured at each
step:

```python
import jax.numpy as jnp
from fempy import Analysis, Dirichlet, shapes
from fempy import materials as M
from fempy.application import Application, Output, Parameter, Study


def ramp(t):
    return t


class Tension(Application):
    name, version = "tension", "1"
    parameters = [
        Parameter("E", 200e3, (100e3, 300e3), "MPa"),
        Parameter("sy", 250.0, (150.0, 400.0), "MPa"),
        Parameter("H", 2000.0, (100.0, 1e4), "MPa", scale="log")]
    outputs = [Output("force", per="step", unit="N"),
               Output("work", unit="N mm")]

    def setup(self, n=10):
        self.domain = shapes.rectangle(100.0, 10.0, nx=n, ny=1)
        self.times = [0.1 * i for i in range(1, 11)]

    def build(self, p):
        law = M.Plastic(M.isotropic(p["E"], 0.3), M.Mises(p["sy"]),
                        H=p["H"])
        return Analysis(self.domain, law, constraints=[
            Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
            Dirichlet("right", 1.0, comps=0, amplitude=ramp)])

    def record(self, an):
        return {"force": an.reaction["right"][:, 0].sum()}

    def final(self, an, result):
        return {"work": 0.1 * jnp.sum(result.outputs["force"])}
```

The parts of the class are the following:

- `parameters` lists the parameters
  ({class}`~fempy.application.Parameter`): the name, the default value,
  the bounds, the unit and the scale. The bounds are those that fits and
  studies use by default. A parameter known only to an order of
  magnitude, such as the hardening here, is sampled and optimized in its
  logarithm, with `scale="log"`;
- `outputs` lists the outputs ({class}`~fempy.application.Output`): one
  value per step, from `record`, or one per run, from `final`;
- `setup` makes what does not depend on the parameters: the domain and
  the times of the steps. Its arguments are the *options* of the
  application, e.g. the number of the elements `n`, which are fixed when
  the application is made;
- `build` makes the analysis at the values of the parameters, given as
  the dict `p`;
- `record` gives the outputs after each step, and `final` those of the
  whole run. The work is here approximated by the sum of the forces
  times the step of the displacement, 0.1 mm.

The values in `p` are traced by JAX, so that they must be passed on into
the model, i.e. to the laws, the loads, the constraints or the further
arguments of an {class}`~fempy.materials.of`. A function that reads a
parameter from elsewhere, e.g. from a global variable, would keep its
first value in the compiled functions. The functions that the model
uses, e.g. the amplitude `ramp`, are defined once, at the level of the
module, and the domain is made in `setup`, since anything made anew in
`build` would be compiled again at each run. {meth}`Application.check
<fempy.application.Application.check>` finds both mistakes:

```python
app = Tension()
print(app.check())
```

```text
Tension()
```

## Runs and derivatives

{meth}`Application.run <fempy.application.Application.run>` runs the
application at the defaults, or at other values given by name, and
returns a {class}`~fempy.application.Result`:

```python
r = app.run()
print(r.status, r.outputs["force"].round(1))
r = app.run(sy=300.0)
print(r.outputs["force"][-1].round(1), r.outputs["work"].round(1))
```

```text
ok [2197.8 2875.7 2921.9 2954.  2982.  3008.8 3035.2 3061.6 3087.9 3114.3]
3684.5 3433.6
```

The strip yields in the second step, after which the force grows by the
hardening. The status of a run is "ok" when all its steps are done,
"failed" when a step did not converge, e.g. at a limit load, or the
failure criterion {meth}`~fempy.application.Application.failed` was met,
and "error" otherwise. A failed run is a result too. Its outputs hold
the steps before the failure, and also the step in which the criterion
was met.

The derivatives of an output with respect to the parameters are given by
{meth}`Application.jacobian <fempy.application.Application.jacobian>`,
at the last step by default, or at all of them with `at=None`:

```python
value, d = app.jacobian("force", ["E", "sy", "H"], at=None)
for name in ["E", "sy", "H"]:
    print(name, d[name][[0, 1, -1]].round(4))
```

```text
E [0.011  0.0005 0.0002]
sy [ 0.     11.0541 11.4042]
H [0.     0.0086 0.1123]
```

The force of the elastic first step depends on $E$ only. After the yield
it depends mostly on $\sigma_y$, and the dependence on $H$ grows with
the plastic strain. The derivatives are exact, and they are taken in the
forward mode by default, with `mode="reverse"` as the other option (see
[Derivatives](derivatives.md)). {meth}`Application.grad
<fempy.application.Application.grad>` gives the gradient of a scalar
output, and {meth}`Application.objective
<fempy.application.Application.objective>` a function and its gradient
for an optimizer, in the unit coordinates of the parameters.

## Fits

{meth}`Application.fit <fempy.application.Application.fit>` fits the
parameters to data by least squares, by
{func}`scipy.optimize.least_squares` with the exact Jacobians. Let us
make synthetic data, the forces of a run at known values with a noise of
5 N, and fit all three parameters from their defaults:

```python
import numpy as np

truth = {"E": 210e3, "sy": 270.0, "H": 1500.0}
data = app.run(**truth).outputs["force"]
data = data + 5.0 * np.random.default_rng(0).standard_normal(data.shape)
fit = app.fit("force", data, ["E", "sy", "H"], sigma=5.0)
print(fit.success, fit.evaluations, round(fit.chi2_dof, 2))
for name in fit.free:
    print(f"{name}: {fit.x[name]:.1f} +- {fit.std[name]:.1f}")
print(fit.corr.round(2))
```

```text
True ... 0.72
E: 210050.8 +- 454.9
sy: 270.2 +- 0.3
H: 1466.9 +- 50.1
[[ 1.   -0.04  0.02]
 [-0.04  1.   -0.88]
 [ 0.02 -0.88  1.  ]]
```

The fitted values lie within one standard deviation of the true ones.
The standard deviations follow from the covariance of the linearized
problem, $(\mathbf{J}^T \mathbf{J})^{-1}$, which is that of the
parameters when `sigma` is the standard deviation of the noise. The
correlations show what the data identify. The yield stress and the
hardening are strongly correlated, $-0.88$, since a higher yield stress
with a lower hardening gives similar forces over this range of strains.
The singular values `fit.sv` of the Jacobian, scaled by the values of
the parameters, show the same: a small one belongs to a combination of
the parameters that the data hardly see. Fits of many sets of data at
once are made by {meth}`Application.fit_batch
<fempy.application.Application.fit_batch>`, as described in [Batched
runs and GPU workers](batches.md). The theory of the fits is given in
[Fits of
parameters](../theory/methods/derivatives.md#fits-of-parameters).

## Studies

A {class}`~fempy.application.Study` samples the parameters of an
application, runs the points, and stores each result in a directory as
soon as its run ends. Let us sample the yield stress and the hardening
at eight points of a Sobol sequence over their bounds:

```python
st = Study(app, "studies/tension", free=["sy", "H"])
points = st.sample(8)
results = st.run()
X, Y = st.arrays("work")
print(X.shape, Y.shape)
print(X[:2].round(1), Y[:2].round(1))
```

```text
(8, 2) (8,)
[[ 362.6 7290.1]
 [ 262.9  215.7]] [4311.6 2958.9]
```

The other parameters keep their defaults, or the values given by
`fixed`. {meth}`Study.arrays <fempy.application.Study.arrays>` gives the
parameters and an output of the runs as arrays, e.g. for a surrogate
model, and {meth}`Study.table <fempy.application.Study.table>` gives all
the runs as a table of pandas. A study that is stopped loses only the
runs in progress. Made again with the same directory and sampled again,
it has the same points and finds their stored runs. {meth}`Study.run
<fempy.application.Study.run>` then runs only the points that have none:

```python
st = Study(app, "studies/tension", free=["sy", "H"])
st.sample(8)
print(len(st.pending()), len(st.run()))
```

```text
0 0
```

The runs are stored under keys made of the application's name, version
and options and of the values of all the parameters. A directory holds
the study of one application, version, options and choice of the free
and the fixed parameters. A study with any of these changed is therefore
refused there, and it is given a directory of its own.
{meth}`Study.jacobians <fempy.application.Study.jacobians>` stores the
derivatives of the points next to their runs, and {meth}`Study.evaluate
<fempy.application.Study.evaluate>` runs new points in the unit
coordinates. The runs are divided among worker processes, or run in
batches on GPUs, as described in [Batched runs and GPU
workers](batches.md).

## Applications without steps

An application may have no steps. If `setup` sets no `times`, `build`
returns a {class}`~fempy.model.Model` or a list of them, and `final`
solves them. This suits steady problems and the ensembles of cells of
homogenization ({mod}`fempy.homogenization`). An example is given with
{class}`~fempy.application.Application`.

## See also

- {mod}`fempy.application` in the API reference.
- [Fits of
  parameters](../theory/methods/derivatives.md#fits-of-parameters) on
  the theory pages.
- The example of an [ensemble of random
  cells](../examples/sve_ensemble.rst), an application without steps
  sampled by a study.
- The package `applications/fwd` of the repository: the falling weight
  deflectometer test of the [pavement example](../examples/fwd.rst) as
  an application, with the back-calculation of the moduli of the layers
  by fits.
