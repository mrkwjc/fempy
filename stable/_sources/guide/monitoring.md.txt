# Monitoring, checkpoints and restarts

A long analysis needs to be watched while it runs, and it should not be
lost when it stops. A run may stop at the time limit of a job on a
cluster, by a failure of the machine, or by the user. In fempy both
tasks are done by a {class}`~fempy.monitor.Monitor`. It records how an
analysis goes through its steps, prints the rows as they come, ends a
run after a time limit, and saves the analysis now and then to a
*checkpoint*. In what follows, the course of a run is recorded and shown
first. Then a run is stopped at its time limit, and it is resumed from
its checkpoint. Finally, the steps taken in a loop of the user's own are
recorded.

## The course of a run

Let us consider the bar of [Derivatives](derivatives.md), here of
quadratic elements, stretched in steps of adaptive length. The monitor
records two metrics of the user's own after each step, the displacement
`u` and the force `P` of the right end, and prints the rows:

```python
from fempy import Analysis, Dirichlet, Monitor, shapes
from fempy import materials as M

d = shapes.rectangle(1.0, 0.1, nx=10, ny=1, etype="quad8")


def ramp(t):
    return t


def bar():
    law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    return Analysis(d, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("right", 0.004, comps=0, amplitude=ramp)])


metrics = {"u": lambda an: an.u["right"][:, 0].mean(),
           "P": lambda an: an.reaction["right"][:, 0].sum()}
an = bar()
results = an.advance(1.0, dt=0.1,
                     monitor=Monitor(metrics, disp=True, initial=True))
```

```text
step     0  t 0           dt 0          it   0  cuts 0       ...s  u 0.0000e+00  P 0.0000e+00
step     1  t 0.1         dt 0.1        it   1  cuts 0       ...s  u 4.0000e-04  P 8.7912e+00
step     2  t 0.25        dt 0.15       it   1  cuts 0       ...s  u 1.0000e-03  P 2.1978e+01
step     3  t 0.475       dt 0.225      it   4  cuts 0       ...s  u 1.9000e-03  P 2.8549e+01
step     4  t 0.8125      dt 0.337      it   4  cuts 0       ...s  u 3.2500e-03  P 2.8801e+01
step     5  t 1           dt 0.188      it   4  cuts 0       ...s  u 4.0000e-03  P 2.8844e+01
```

Each row shows the number of the step, the time reached, the length of
the step, its Newton iterations and cuts, the seconds since the start,
and the metrics. With `initial=True` the history starts with a row of
the initial state, so that the curves start at zero. The steps grow
while they converge easily, i.e. in at most half of `maxiter`
iterations. With `disp=n` only every n-th row is printed, together with
the last one of each call. The monitor stays attached to the analysis,
as `an.monitor`, and its {attr}`~fempy.monitor.Monitor.history` holds
the rows as arrays:

```python
h = an.monitor.history
print(list(h))
print(h["P"].round(3))
print(an.monitor.info[0]["call"], an.monitor.info[0]["ended"])
```

```text
['step', 'call', 'resume', 't', 'dt', 'iterations', 'cuts', 'sweeps', 'wall', 'u', 'P']
[ 0.     8.791 21.978 28.549 28.801 28.844]
advance end
```

The column `call` counts the calls of
{meth}`~fempy.analysis.Analysis.run` and
{meth}`~fempy.analysis.Analysis.advance`, and also each series of steps
recorded by hand (see below). The column `resume` counts the restarts,
and `sweeps` the iterations of a coupled analysis (see [Coupled
fields](coupled.md)). The entries of `an.monitor.info` describe the
calls: when they started, the versions of fempy and JAX, how many steps
they took and why they ended. {meth}`Monitor.plot
<fempy.monitor.Monitor.plot>` draws the history by matplotlib, e.g. the
force against the displacement:

```{code-block} python
fig = an.monitor.plot(x="u", y="P", fname="bar.png")
```

## Time limits and checkpoints

A monitor with `tmax` ends each call after the step that exceeds this
many seconds, and the call then ends with `ended` set to "tmax". A
monitor with `checkpoint` saves the analysis to that file every
`interval` seconds, 600 by default, and at the end of each call. The
file is that of {meth}`Analysis.save <fempy.analysis.Analysis.save>`. It
keeps everything that the next steps start from: the time, the solution
with its rates, the state of the materials, the values that the
constraints and the integrator carry over, the recorded results and the
history of the monitor.

A long run is thus written as a script that goes on from its last
checkpoint when it is started again. The analysis is built in the same
way each time, since its model, i.e. its laws, loads and amplitudes, is
code and is not saved. The monitor is attached before the load, so that
the saved history goes into it. Let us simulate a job that is stopped by
its time limit after the first of ten steps:

```python
import os

times = [0.1 * i for i in range(1, 11)]


def job(tmax=None):
    an = bar()
    an.monitor = Monitor(metrics, tmax=tmax, checkpoint="bar.npz")
    if os.path.exists("bar.npz"):
        an.load("bar.npz")
    an.run(times[len(an.times):])
    return an


an = job(tmax=0.0)
print(an.ended, an.times)
```

```text
tmax [0.1]
```

The run ended at its time limit and left its checkpoint. The same
script, started again, goes on from it with the remaining steps:

```python
an = job()
print(an.ended, len(an.times))
print(an.monitor.history["resume"])
print([info["ended"] for info in an.monitor.info])
```

```text
end 10
[0 1 1 1 1 1 1 1 1 1]
['tmax', 'end']
```

The steps after the restart have `resume` 1, and the history of both
calls is kept in one monitor. The results are those of a run without the
stop. A coupled analysis is saved and loaded in the same way. In a job
on a cluster, `tmax` is set somewhat below the time limit of the job, so
that the last checkpoint is written before the job is killed, and the
job is submitted again until the run has ended.

The functions of the metrics are code too, and they are not saved. A
monitor loaded alone, by {meth}`Monitor.load
<fempy.monitor.Monitor.load>`, has their names with None, and they are
set again before it records further steps. A monitor attached to an
analysis before {meth}`Analysis.load <fempy.analysis.Analysis.load>`
keeps its own metrics and options, as above.

## Steps of the user's own

{meth}`Analysis.step <fempy.analysis.Analysis.step>` takes a single
step, e.g. in a loop that changes the model between the steps. Such
steps are recorded by {meth}`Monitor.record
<fempy.monitor.Monitor.record>`, which also returns whether the time
limit is over:

```python
an = bar()
m = an.monitor = Monitor(metrics, tmax=3600.0)
for t in [0.25, 0.5, 0.75, 1.0]:
    an = an.step(t)
    if m.record(an):
        break
print(m.info[0]["call"], m.history["iterations"])
```

```text
record [1 4 4 4]
```

The checkpoints of such a loop are saved every `interval` seconds, and
the analysis may be saved by {meth}`Analysis.save
<fempy.analysis.Analysis.save>` at any other time.

## See also

- {mod}`fempy.monitor` in the API reference, and the methods
  {meth}`Analysis.save <fempy.analysis.Analysis.save>` and
  {meth}`Analysis.load <fempy.analysis.Analysis.load>`.
- The example of a [pumping test](../examples/pumping_test.rst), which
  is stopped and resumed from its checkpoint.
- [Results in files](files.md): the results of a saved analysis loaded
  without its script.
