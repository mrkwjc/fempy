# Installation

fempy requires Python 3.12 or newer. Its required dependencies are JAX
(version 0.12 or newer), NumPy and SciPy, which are installed together
with it. Below Python 3.14, zstandard is installed as well, so that the
compilation cache of JAX is compressed in the same way as by the
standard library of Python 3.14. In what follows, the installation of
fempy is described first. Then the optional dependencies and the use of
a GPU are described. Finally, it is shown how the tests are run.

## Installing fempy

The released version of fempy is installed from PyPI by:

```
pip install fempy
```

The development version is installed from the
[repository](https://github.com/mrkwjc/fempy) by:

```
pip install "fempy @ git+https://github.com/mrkwjc/fempy"
```

An editable install of a clone, which is used to develop fempy, run its
tests and build the documentation, is described in
[CONTRIBUTING.md](https://github.com/mrkwjc/fempy/blob/main/CONTRIBUTING.md).

## Optional dependencies

Some features of fempy rely on packages that are not installed by
default. These packages are grouped into *extras*, which are listed in
the following table.

| Extra | Installs | Used for |
|---|---|---|
| `mesh` | gmsh | meshing from geometry or CAD files, reading meshes, the gmsh viewer |
| `xdmf` | h5py | XDMF output with HDF5 data |
| `pardiso` | pypardiso | Intel MKL PARDISO, a direct solver for the CPU (x86) |
| `amg` | pyamg, numba | algebraic multigrid for large problems |
| `cudss-cu12`, `cudss-cu13` | nvmath-python | NVIDIA cuDSS, a direct solver for the GPU (CUDA 12 or 13) |
| `test` | pytest, pytest-xdist, pandas | running the tests |
| `examples` | matplotlib, gmsh, h5py | running the examples |
| `docs` | sphinx, myst-parser, furo, sphinx-gallery, sphinxcontrib-bibtex (and `examples`) | building the documentation |

The extras are given in brackets after the name of the package. For
example, meshing by gmsh and the PARDISO solver are installed by:

```
pip install "fempy[mesh,pardiso]"
```

Without PARDISO, the direct solves on the CPU are made by SuperLU of
SciPy, which is slower on large problems.

## GPU

fempy runs on the GPU through JAX. For this purpose, the CUDA build of
JAX is installed as described in the [JAX installation
guide](https://docs.jax.dev/en/latest/installation.html). Direct solves
on the GPU require, in addition, NVIDIA cuDSS. It is installed by the
extra `cudss-cu12` or `cudss-cu13`, matching the CUDA version of JAX. It
should be noted that fempy works in double precision, since it enables
the `x64` mode of JAX. Therefore its speed on a GPU depends on the
double-precision performance of the GPU, which on many models is a small
fraction of the single-precision one.

## Testing

The tests require the extra `test`, and they are run in the root
directory of a clone by:

```
pytest              # serial
pytest -n auto      # in parallel (pytest-xdist)
```

The tests of fempy itself are also part of the installed package. They
are run from any directory by `pytest --pyargs fempy.tests -n auto`,
which checks an installation. The tests of the optional solvers are
skipped without their extras, and the checks of the written files
against the VTK readers without the package `vtk`.

The tests run on the CPU, which is faster for their small problems and
allows parallel runs. The default device of JAX is used instead when the
environment variable `FEMPY_TEST_GPU=1` is set. Moreover, the tests use
the persistent compilation cache of JAX in `~/.cache/fempy/jax`, so that
repeated runs skip most of the compilation. The cache is turned off by
`FEMPY_NO_CACHE=1`. The scripts of the user can use the cache too, by
calling {func}`fempy.compilation_cache` at their start.
