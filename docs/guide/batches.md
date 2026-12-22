# Batched runs and GPU workers

A study, a fit of many data sets or the training of a surrogate model
needs many runs of one model, at many points of its parameters. In fempy
they are spread in two ways. On the CPU, the points are divided among
*worker processes*, each running one point at a time on its own core. On
a GPU, the points are run in *batches*: the steps of all the runs of a
batch are computed together, as one vectorized program, and their linear
systems are solved together. The two ways are combined by *GPU workers*,
i.e. processes that each run batches on a GPU. In what follows, batches
are introduced on a small application first, for runs, derivatives and
fits. Then the workers are described, on the CPU and on GPUs. Finally,
the choice between them is discussed. The applications and studies
themselves are described in [Applications and studies](applications.md).

## An application for batches

Let us consider the wall of [Models and analyses](models.md), 0.2 m of
concrete heated to 60 °C on one face and cooled by the air at 20 °C on
the other. Its conductivity $k$ and the film coefficient $h$ of the air
are the parameters, and the temperature of the cooled face at each hour
of a day is the output. The linear solver is an option of the
application, so that the same class runs on the CPU and on a GPU:

```python
import numpy as np
from fempy import Analysis, Convection, Dirichlet, Heat, Material, nField
from fempy import shapes
from fempy import materials as M
from fempy.application import Application, Output, Parameter, Study


class Wall(Application):
    name, version = "wall", "1"
    parameters = [Parameter("k", 1.5, (0.5, 3.0), "W/m/K"),
                  Parameter("h", 10.0, (2.0, 50.0), "W/m^2/K", scale="log")]
    outputs = [Output("T", per="step", unit="C")]

    def setup(self, n=20, solver="auto"):
        self.domain = shapes.rectangle(0.2, 0.05, nx=n, ny=1, etype="quad8")
        self.times = [3600.0 * i for i in range(1, 25)]
        self.solver = solver

    def build(self, p):
        concrete = Material(heat=M.Fourier(p["k"]), rho=2400.0, c=900.0)
        wall = Heat(self.domain, concrete,
                    constraints=[Dirichlet("left", 60.0)],
                    loads=[Convection("right", h=p["h"], T_inf=20.0)])
        return Analysis(wall, u=nField(self.domain, 20.0),
                        solver=self.solver)

    def record(self, an):
        return {"T": an.u["right"].mean()}


app = Wall()
```

## Batches

{meth}`Application.run_batch <fempy.application.Application.run_batch>`
runs many points at once. The points that share the structure of the
model are run together. Their results are those of single runs, up to
round-off:

```python
points = [{"k": k, "h": h} for k in (1.0, 2.0) for h in (5.0, 20.0)]
batch = app.run_batch(points)
single = [app.run(**p) for p in points]
print([r.status for r in batch])
print([round(float(r.outputs["T"][-1]), 2) for r in batch])
print(max(float(abs(a.outputs["T"] - b.outputs["T"]).max())
          for a, b in zip(batch, single)) < 1e-10)
```

```text
['ok', 'ok', 'ok', 'ok']
[39.34, 27.96, 46.57, 33.33]
True
```

The derivatives at many points are given by
{meth}`Application.jacobian_batch
<fempy.application.Application.jacobian_batch>`, which returns the
value, the derivatives and the result of each point:

```python
value, d, result = app.jacobian_batch("T", points)[0]
print(round(float(value), 4), {k: round(float(v), 4) for k, v in d.items()})
```

```text
39.3373 {'k': 11.3127, 'h': -1.7969}
```

A higher conductivity lets more heat through the wall, which warms its
cooled face, while a higher film coefficient cools it.
{meth}`Application.fit_batch <fempy.application.Application.fit_batch>`
fits the parameters to many data sets at once. The fits run side by
side, and the differentiated runs of each round are computed as one
batch. When one fit ends, the next one takes its place. Let us fit three
walls, each measured with a noise of 0.1 °C:

```python
rng = np.random.default_rng(0)
truths = [{"k": 1.2, "h": 8.0}, {"k": 2.5, "h": 30.0}, {"k": 0.8, "h": 4.0}]
problems = []
for p in truths:
    T = app.run(**p).outputs["T"]
    problems.append({"data": T + 0.1 * rng.standard_normal(T.shape)})
fits = app.fit_batch("T", problems, ["k", "h"], sigma=0.1)
for fit in fits:
    print({k: round(float(v), 2) for k, v in fit.x.items()})
```

```text
{'k': 1.2, 'h': 8.02}
{'k': 2.46, 'h': 29.36}
{'k': 0.8, 'h': 3.98}
```

Each problem gives its own data and, optionally, its own `sigma`,
starting point `x0`, parameters `params`, bounds and prior. The common
arguments are those of {meth}`Application.fit
<fempy.application.Application.fit>`. A fit that fails, e.g. by a run
that does not converge, is returned as its exception, and the other fits
go on. Finally, a {class}`~fempy.application.Study` runs its points in
batches by `run(batch=...)`:

```python
st = Study(app, "studies/wall", free=["k", "h"])
st.sample(16)
results = st.run(batch=8)
X, Y = st.arrays("T")
print(X.shape, Y.shape, len(st.pending()))
```

```text
(16, 2) (16,) 0
```

Each new size of a batch is compiled once.
{meth}`~fempy.application.Application.fit_batch` therefore pads its
batches with copies, to a power of 2 by default, or to the full size
with `pad="full"`, so that there is one compilation.

## Batches on a GPU

On the CPU the batches above gain little, since the work of each point
remains, and the points are better divided among workers (see below).
Their use is on a GPU, where a single run of a small model leaves most
of the device idle. A process runs on the GPU when JAX finds one, i.e.
with the CUDA build of JAX installed and `JAX_PLATFORMS` not set to
"cpu". The linear systems of a batch are then best solved by cuDSS, by
one batched factorization for all the points:

```{code-block} python
app = Wall(solver="cudss")
results = app.run_batch(points)
```

cuDSS needs nvmath-python (`pip install "fempy[cudss-cu12]"` or
`"fempy[cudss-cu13]"`, by the version of CUDA). With PARDISO, the
factorizations of a batch run on the threads of the CPU instead. The
costs per point of the Jacobians of the falling weight deflectometer
test, in batches of up to sixteen points on a V100S GPU, are given on
the theory page in [Many points at
once](../theory/methods/derivatives.md#many-points-at-once). In batches
of sixteen points, the Jacobian of all the histories of a point costs
less than a plain run of a single point alone.

The runs on a GPU are not reproducible to the last bit, since the sums
of the assembly are taken in no fixed order. The results thus differ by
round-off between the runs, e.g. by about $10^{-12}$ relative. The XLA
flag `--xla_gpu_deterministic_ops=true` makes the assembly reproducible,
while cuDSS stays nondeterministic.

## Workers

The worker processes of a study are started by {meth}`Study.workers
<fempy.application.Study.workers>`. Within its block,
{meth}`~fempy.application.Study.run`,
{meth}`~fempy.application.Study.jacobians` and
{meth}`~fempy.application.Study.evaluate` use the same processes, which
compile the model once. Each worker makes the application again from its
class and its options. The class must thus be defined in a module that
the workers can import, e.g. `wall.py`, not in an interactive session.
The script that starts the workers runs its study under `if __name__ ==
"__main__":`, since each worker imports the script:

```{code-block} python
from fempy.application import Study
from wall import Wall

if __name__ == "__main__":
    st = Study(Wall(), "studies/wall", free=["k", "h"])
    st.sample(1000)
    with st.workers(24):
        st.run()
```

By default there are as many workers as there are physical cores that
the process may use, e.g. under `numactl` or `taskset`. On Linux, each
worker is pinned to its own core, while on other systems only its number
of threads is set. With `threads=n` each worker has `n` cores, e.g. for
the multithreaded PARDISO of a large model. A `timeout` stops a worker
whose run takes too long. Its point gets the status "error", and a new
worker goes on. A worker that dies is replaced as well. Since each
result is stored as soon as its run ends, a stopped study goes on from
its directory, as described in [Applications and
studies](applications.md#studies).

## GPU workers

With `gpus`, the workers run batches on GPUs. Each worker sees only its
own GPU, and the workers of one GPU share its memory and the cores near
it evenly. The main process runs no points itself. It is started with
`JAX_PLATFORMS=cpu`, so that it does not take the memory of a GPU:

```{code-block} python
if __name__ == "__main__":
    app = Wall(solver="cudss")
    st = Study(app, "studies/wall-gpu", free=["k", "h"])
    st.sample(10000)
    with st.workers(gpus=[0, 0, 1, 1, 2, 2, 3, 3]):
        st.run(batch=64)
```

```{code-block} bash
JAX_PLATFORMS=cpu python study.py
```

The study has a directory of its own, since the option `solver` makes it
another study (see [Applications and studies](applications.md#studies)).
The list `gpus` gives the GPU of each worker. With two workers per GPU,
as above, one worker prepares its batch on the CPU while the other
computes on the GPU. A number, e.g. `gpus=4`, starts one worker on each
of that many GPUs. The fits of many data sets are spread over GPUs in
the same way, by `fit_batch(..., gpus=4)`, or by several calls within
the block of {meth}`Application.workers
<fempy.application.Application.workers>`, which keeps the workers and
their compiled programs between the calls:

```{code-block} python
with app.workers(gpus=4):
    fits = app.fit_batch("T", problems, ["k", "h"], sigma=0.1)
    more = app.fit_batch("T", others, ["k", "h"], sigma=0.1)
```

## Which way to choose

The final performance depends highly on the problem solved: on the size
of the model, on its nonlinearity and its number of steps, on whether
derivatives are computed, and on the hardware. The recommendations below
are therefore general, and a few dozen points run both ways, by CPU
workers and by GPU workers, show which way is faster for a given model
and machine, before a large study is started. On a CPU, the work of each
point remains, whether it is run alone or in a batch, while the cores of
a CPU run the points of a small model quickly, side by side. On a GPU, a
single run leaves much of the device idle, so that batches pay, more for
small models than for large ones. The size of a batch is limited by the
memory of the GPU, and its gain levels off before that limit. The ways
for each kind of machine are thus as follows:

- **A machine with CPUs only.** The points of a study are divided among
  workers, one per core, by {meth}`Study.workers
  <fempy.application.Study.workers>` or by `st.run(workers=None)`.
  Batches gain little there, since the work of each point remains. A
  large model whose single run uses several cores well, e.g. by the
  multithreaded PARDISO, is given fewer workers with `threads=n` cores
  each. The fits of many data sets have no CPU workers so far:
  `fit_batch` runs them in one process, with the factorizations of a
  batch on the threads of PARDISO.
- **A machine with one GPU.** The points are run in batches by two GPU
  workers on the GPU, `gpus=[0, 0]`, so that one of them prepares its
  batch while the other computes. A batch of some tens of points is a
  good start, fewer for a large model. For a small model, a CPU of many
  cores may be as fast, and the two ways are worth comparing. A model so
  large that even a batch of two does not fit in the memory of the GPU
  is run one point at a time, by GPU workers without `batch`.
- **A machine with several GPUs.** The points are spread over the GPUs
  by two GPU workers on each, e.g. `gpus=[0, 0, 1, 1, 2, 2, 3, 3]`, with
  batches as on one GPU, and the fits by `fit_batch(..., gpus=4)`. The
  main process is started with `JAX_PLATFORMS=cpu`, and the workers
  share the cores of the machine, each the cores near its GPU.
- **A single large model**, e.g. a three-dimensional one of millions of
  degrees of freedom, is run alone, with a solver suited to its size:
  cuDSS on a GPU whose memory holds its factors, else PARDISO on all the
  cores or the iterative solvers (see [Linear
  solvers](../theory/methods/linear-solvers.md)).

The precision matters as well. fempy computes in double precision, i.e.
in 64-bit floats (the `x64` mode of JAX). The GPUs of data centres, e.g.
the V100, A100 and H100, compute in double precision at half of their
single-precision rate. Most other GPUs, e.g. those of the GeForce and
RTX series and the T4, L4 and L40, do it at 1/32 to 1/64 of that rate,
which is comparable to some cores of a server CPU. On such a GPU, the
CPU workers are often faster at every size of the model. There, too, a
short comparison of the two ways settles the choice.

## See also

- {meth}`Application.run_batch
  <fempy.application.Application.run_batch>`,
  {meth}`Application.jacobian_batch
  <fempy.application.Application.jacobian_batch>`,
  {meth}`Application.fit_batch
  <fempy.application.Application.fit_batch>`, {meth}`Application.workers
  <fempy.application.Application.workers>` and {meth}`Study.workers
  <fempy.application.Study.workers>` in the API reference.
- [Many points at
  once](../theory/methods/derivatives.md#many-points-at-once) and
  [Linear solvers](../theory/methods/linear-solvers.md) on the theory
  pages.
- The example of an [ensemble of random
  cells](../examples/sve_ensemble.rst), whose apparent stiffnesses are
  computed together for all the cells.
