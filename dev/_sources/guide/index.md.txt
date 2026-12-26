# User guide

The user guide describes how fempy is used: how a model is built and
run, how its results are differentiated and kept, and how many runs are
made and compared. It assumes the first analysis of [Getting
started](../getting-started.md). Each page explains one task on small
examples, whose code is complete. The blocks of a page, run one after
another, make one script, and each block is followed by what it prints.
The code of the pages is run by the tests of fempy, so that it works
with the current version. The details of the classes and functions are
given in the [API reference](../api/index.rst), and the equations in the
[theory](../theory/index.md). The problems for which fempy is designed,
and what it does not provide so far, are described first, in [When to
use fempy](when-to-use.md).

The other pages follow the course of a study:

- [Domains, elements and fields](domains.md): meshes of basic shapes and
  of gmsh, their groups and geometry, the element types, and the fields
  on them;
- [Models and analyses](models.md): materials, physics, constraints and
  loads, and analyses in load steps, in time and in dynamics;
- [Coupled fields](coupled.md): fields that act on each other, solved in
  turn or as one system;
- [Derivatives](derivatives.md): the derivatives of results with respect
  to the parameters, in the forward and the reverse mode;
- [Results in files](files.md): files for other programs, and exact
  files for fempy;
- [Monitoring, checkpoints and restarts](monitoring.md): the course of a
  run, time limits, and runs that go on after a stop;
- [Applications and studies](applications.md): models with named
  parameters and outputs, their derivatives, fits and samples;
- [Batched runs and GPU workers](batches.md): many points at once on a
  GPU, and studies on several processes and GPUs;
- [Extending fempy](extending.md): laws, yield surfaces and weak forms
  of the user's own.

```{toctree}
:hidden:

when-to-use
domains
models
coupled
derivatives
files
monitoring
applications
batches
extending
```
