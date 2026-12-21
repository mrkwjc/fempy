"""
The session setup of fempy's tests: by fempy/tests/conftest.py, so that
the tests of an installed fempy (pytest --pyargs fempy.tests) run as in
the repository, and by the repository's conftest.py (before, for the
examples of the docstrings and the applications' tests too).

- Tests run on the CPU: faster for their small problems and needed for
  parallel runs ('pytest -n auto', pytest-xdist), as the workers cannot
  share one GPU. Set FEMPY_TEST_GPU=1 (or JAX_PLATFORMS) for the default
  device. (Set before JAX's backends start: importing fempy does not
  start them.)
- JAX's persistent compilation cache (fempy's default location) makes
  repeated runs several times faster. Parallel workers share it (its
  writes are atomic). Set FEMPY_NO_CACHE=1 to run without it (studies
  too: see Study's 'cache').
- Every Analysis step of a faster tier (K once, or one evaluation and
  one solve: fempy.linearity) is also solved by newton iterations and
  must agree (Analysis._check_tier): a law's or effect's linearity
  above the truth fails the test that uses it. Set FEMPY_NO_TIER_CHECK=1
  to skip it (timing runs).
"""
import os

_DONE = False


def setup():
    """The setup above (once in a process)."""
    global _DONE
    if _DONE:
        return
    _DONE = True
    import jax

    import fempy
    import fempy.analysis
    if not os.environ.get("FEMPY_TEST_GPU"):
        os.environ.setdefault("JAX_PLATFORMS", "cpu")   # (xdist workers)
        jax.config.update("jax_platforms", os.environ["JAX_PLATFORMS"])
    if not os.environ.get("FEMPY_NO_CACHE"):
        fempy.compilation_cache()
    if not os.environ.get("FEMPY_NO_TIER_CHECK"):
        fempy.analysis._CHECK_TIERS = True
