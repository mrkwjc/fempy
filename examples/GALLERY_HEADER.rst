Examples
========

The examples solve single problems step by step. Each of them describes
the model, its solution and its results. Every example is a script in the
``examples`` folder of the repository, which is run from the root of the
repository, e.g. ``python examples/cantilever.py``. The scripts need the
packages of the ``examples`` extra, i.e. matplotlib, gmsh and h5py, which
are installed by ``pip install -e ".[examples]"``. Studies over the
parameters of some of these problems, compared with closed-form and
published results, are given in the ``verification`` folder.
