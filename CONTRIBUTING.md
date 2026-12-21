# Contributing to fempy

Thank you for your interest in fempy. Bug reports, questions, ideas and
pull requests are all welcome. Everyone taking part is expected to
follow the [code of conduct](CODE_OF_CONDUCT.md).

## Questions and bug reports

Use the [issue tracker](https://github.com/mrkwjc/fempy/issues). A
useful bug report contains:

- a short script that shows the problem, as small as possible;
- what you expected and what happened (the full traceback for an
  error);
- the versions of fempy, JAX and Python, and the device (CPU or GPU):

  ```
  python -c "import sys, jax, fempy; print(fempy.__version__, jax.__version__, sys.version, jax.devices())"
  ```

Security issues are not reported in public: see
[SECURITY.md](SECURITY.md).

## Development setup

```
git clone https://github.com/mrkwjc/fempy
cd fempy
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,examples]"
```

The extras `pardiso` (PARDISO, x86) and `amg` (algebraic multigrid) add
the optional solvers and their tests; `docs` adds the documentation
tools. Without an extra, its tests are skipped.

## Tests

```
pytest -n auto          # in parallel (pytest-xdist)
pytest fempy/tests/test_solvers.py -k pardiso     # a selection
```

- Tests run on the CPU: their problems are small and parallel workers
  cannot share one GPU. Set `FEMPY_TEST_GPU=1` to run them on the
  default device.
- JAX's persistent compilation cache (`~/.cache/fempy/jax`) makes
  repeated runs several times faster; set `FEMPY_NO_CACHE=1` to run
  without it.
- Every step of a faster solution tier (a linear problem's single
  solve) is checked against Newton iterations: a law declared more
  linear than it is fails the test that uses it.
- With all extras and `vtk` (the checks of the written files against
  the VTK readers) installed, no test should be skipped, apart from
  those of cuDSS and of workers on GPUs on a machine without one.
- `pytest --pyargs fempy.tests -n auto` runs the tests of an installed
  fempy from any directory (`fempy/tests/conftest.py`).

New code comes with tests. Derivatives are tested against central
finite differences, and results against analytical solutions or
reference values where they exist.

The source is checked by [pyflakes](https://pypi.org/project/pyflakes/),
as in CI:

```
pyflakes fempy examples verification benchmarks applications
```

## Documentation

```
pip install -e ".[docs]"
sphinx-build -W docs docs/_build/html
```

The build runs the examples (only those changed since the last build),
which takes a few minutes the first time; do not use parallel builds
(`-j`), which fork after JAX is imported. Warnings are errors (`-W`).
CI builds the documentation for every pull request too; the built pages
are in the run's artifacts (`html`). The published site has a page set
per version: `dev` (the main branch), `stable` (the latest release) and
one per older minor version.

- Hand-written pages are in [MyST Markdown](https://myst-parser.readthedocs.io)
  in [docs](docs).
- Docstrings follow the
  [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html)
  format. The public modules are listed in `REST_DOCSTRINGS` in
  [docs/conf.py](docs/conf.py); a new module must be added there, or its
  docstrings are shown as plain text.
- Examples are scripts in [examples](examples) in the
  [sphinx-gallery](https://sphinx-gallery.github.io) format: a
  docstring with the title and the problem, then sections started by
  `# %%` comments. A new example is added to `EXAMPLES` in
  [docs/_gallery.py](docs/_gallery.py) and to the smoke runs in
  [.github/workflows/tests.yml](.github/workflows/tests.yml).
- Larger designs are described in the design notes
  ([docs/design](docs/design)) before or along with the code.

## Code

- Computations are written in JAX (`jax.numpy`), so that they can be
  compiled, differentiated and run on a GPU; plain NumPy is used only
  where JAX is not suitable (e.g. setting up meshes and sparsity
  patterns).
- fempy runs in double precision (`jax_enable_x64` is set on import).
- Material laws, models and analyses are pytrees: their parameters can
  be traced by JAX transformations. Parameters therefore belong in the
  objects' fields, never in closures or global variables.
- Follow the style of the surrounding code: PEP 8, lines up to 79
  characters, comments that say why rather than what.

## Pull requests

- Branch from `main` and keep a pull request to one topic.
- Include tests and documentation for the change, and an entry under
  "Unreleased" in [CHANGELOG.md](CHANGELOG.md) for a change users will
  notice.
- Commit messages start with the area and what changed, e.g.
  `solvers: PARDISO's factorization reused across steps`, with details
  (reasons, measurements) in the body.
- CI runs the linter, the tests on Python 3.12 to 3.14 with the minimum
  install, and the tests and examples with the optional solvers and
  tools installed; it has to pass before a merge.

By contributing, you agree that your contributions are licensed under
the [Apache License, Version 2.0](LICENSE), like fempy itself.
