# fempy

**Finite element method in Python, built on
[JAX](https://github.com/jax-ml/jax).**

fempy is a finite element framework in which a whole analysis is treated
as a differentiable function of its parameters. It is intended for tasks
that need many runs together with their derivatives, such as the
calibration of material models, sensitivity studies and design. The main
features of fempy are as follows.

- Material laws, including their internal state and return mappings, are
  written as a single method of a small class, which gives the stress.
  Their consistent tangents are obtained by automatic differentiation,
  so that a new law needs neither a hand-derived tangent nor
  hand-derived sensitivities.
- The derivatives of whole time histories are exact, also through
  plasticity, damage, coupled fields and dynamics. They are available in
  the forward and the reverse mode, with respect to the material
  parameters, the loads, the boundary values and the coordinates of the
  nodes.
- An *application* layer turns a model into a function of named
  parameters. It provides sampling studies, least-squares calibration
  and measures of identifiability.
- The runs and the Jacobians of many parameter points are evaluated in
  batches, as one vectorized program. Such batches run on the CPU or on
  one or more GPUs.

```{note}
fempy is at the alpha stage. Its features are covered by about 1500
tests and checked against analytical solutions. However, the API may
still change before version 1.0.
```

## Contents

The documentation is organized as follows. [Installation](install.md)
describes how fempy and its optional dependencies are installed.
[Getting started](getting-started.md) presents a first analysis,
together with its derivative. The [user guide](guide/index.md) first
describes the problems for which fempy is designed. It then explains how
models are built and run, how their results are differentiated and kept,
and how studies are made. The [examples](examples/index.rst) solve
single problems step by step. The [theory](theory/index.md) gives the
equations of the elements, laws, integrators and solvers on which fempy
is based. Finally, the [API reference](api/index.rst) documents the
modules, classes and functions. How fempy is cited, and the support it
has received, is given in [Citing fempy](citing.md).

```{toctree}
:hidden:
:maxdepth: 2

install
getting-started
guide/index
examples/index
theory/index
api/index
roadmap
changelog
citing
Source code on GitHub <https://github.com/mrkwjc/fempy>
```
