"""
Test session setup (at the repository root, so that it runs before the
fempy package, and so JAX, is imported).

- Tests run on the CPU, with JAX's persistent compilation cache, and
  every step of a faster tier checked by newton iterations:
  fempy.tests._session (shared with fempy/tests/conftest.py, for the
  tests of an installed fempy), where the environment variables
  FEMPY_TEST_GPU, FEMPY_NO_CACHE and FEMPY_NO_TIER_CHECK are described.
- FEMPY_TEST_MEMORY=1: the peak memory (max RSS) of each worker and its
  memory at the end, and the test modules that raised the peaks most
  (CI: which tests need fewer workers at once).
- FEMPY_TEST_CLEAR=1: JAX's caches cleared after each test module (the
  compiled functions of a long-lived worker otherwise accumulate:
  measured 23 -> 15 GB of four workers' peaks, the same time with the
  persistent compilation cache). CI sets it.
- The examples of the docstrings (pytest --doctest-modules fempy
  --ignore=fempy/tests) run in a temporary directory each.
"""

import os
import sys
try:
    import resource
except ImportError:                     # (Windows)
    resource = None

import pytest

# before JAX is imported (by fempy)
if not os.environ.get("FEMPY_TEST_GPU"):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

from fempy.tests._session import setup  # noqa: E402

setup()


# the memory report (FEMPY_TEST_MEMORY=1): per test module the growth of
# the process's peak RSS during its tests, and the largest peak after them
_MEMORY = bool(os.environ.get("FEMPY_TEST_MEMORY"))
_MODULES = {}                           # module -> [growth, peak] (MB)
_WORKERS = {}                           # worker -> (peak, modules)


def _peak():
    """The process's peak RSS (MB; ru_maxrss in KB on Linux, in bytes
    on macOS; 0 on Windows)."""
    if resource is None:
        return 0.0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20 if sys.platform == "darwin" else 1024)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not _MEMORY:
        yield
        return
    before = _peak()
    yield
    after = _peak()
    m = _MODULES.setdefault(item.nodeid.split("::")[0], [0.0, 0.0])
    m[0] += after - before
    m[1] = max(m[1], after)


def _rss():
    """The process's current RSS (MB)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:                     # (not Linux)
        pass
    return 0.0


@pytest.fixture(scope="module", autouse=True)
def _clear_after_module():
    """FEMPY_TEST_CLEAR=1: JAX's caches cleared after the module."""
    yield
    if os.environ.get("FEMPY_TEST_CLEAR"):
        import gc
        import jax
        jax.clear_caches()
        gc.collect()


# the examples of the docstrings that need an optional package, skipped
# without it (PARDISO: MKL has no wheels for Apple silicon)
_DOCTEST_NEEDS = {"fempy.solvers.Pardiso": "pypardiso"}


def pytest_collection_modifyitems(config, items):
    import importlib.util
    for item in items:
        need = (_DOCTEST_NEEDS.get(item.name)
                if isinstance(item, pytest.DoctestItem) else None)
        if need and importlib.util.find_spec(need) is None:
            item.add_marker(pytest.mark.skip(reason=f"{need} not installed"))


@pytest.fixture(autouse=True)
def _doctest_directory(request, monkeypatch):
    """The examples of the docstrings (pytest --doctest-modules) run in a
    temporary directory: the files they write go there."""
    if isinstance(request.node, pytest.DoctestItem):
        monkeypatch.chdir(request.getfixturevalue("tmp_path"))


def pytest_sessionfinish(session):
    if _MEMORY and hasattr(session.config, "workeroutput"):   # (xdist)
        session.config.workeroutput["memory"] = (_peak(), _MODULES, _rss())


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    got = getattr(node, "workeroutput", {}).get("memory")
    if got:
        _WORKERS[node.gateway.id] = got


def pytest_terminal_summary(terminalreporter):
    if not _MEMORY:
        return
    workers = _WORKERS or {"main": (_peak(), _MODULES, _rss())}
    w = terminalreporter
    w.section("memory (peak RSS, MB)")
    w.write_line(", ".join(f"{k} {p:.0f}" for k, (p, _, _) in
                           sorted(workers.items())) +
                 f"; sum {sum(p for p, _, _ in workers.values()):.0f}")
    w.write_line("at the end: " + ", ".join(
        f"{k} {r:.0f}" for k, (_, _, r) in sorted(workers.items())))
    modules = {}
    for _, mods, _ in workers.values():
        for name, (growth, peak) in mods.items():
            m = modules.setdefault(name, [0.0, 0.0])
            m[0] += growth
            m[1] = max(m[1], peak)
    w.write_line("the modules raising the peaks most (growth, the largest "
                 "peak after them):")
    for name, (growth, peak) in sorted(modules.items(),
                                       key=lambda kv: -kv[1][0])[:15]:
        w.write_line(f"  {growth:7.0f} {peak:7.0f}  {name}")
