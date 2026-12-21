"""
JAX setup and small helpers used across fempy (compilation_cache is
public): jindex, einsum (small contractions, fast on GPUs).

Imported first by fempy/__init__.py: it enables double precision before
any fempy module creates JAX arrays.
"""

import itertools

import jax
import jax.numpy as jnp

# FEM needs double precision; JAX defaults to float32.
jax.config.update("jax_enable_x64", True)


def jindex(a):
    """
    NumPy index array for indexing traced (JAX) data. Behind an
    optimization barrier, so XLA does not analyse it as a constant: that
    analysis makes compile times grow with the mesh size.
    """
    return jax.lax.optimization_barrier(jnp.asarray(a))


def traces():
    """JAX's transformations active here (jax.jvp, jax.vmap, jax.jit,
    ...; the innermost last), as objects compared by identity; none in
    plain code (or if JAX's private API has changed)."""
    try:
        from jax._src.core import EvalTrace, trace_ctx
        t, out = trace_ctx.trace, []
    except (ImportError, AttributeError):
        return []
    while t is not None and not isinstance(t, EvalTrace):
        out.append(t)
        t = getattr(t, "parent_trace", None)
    return out[::-1]


_UNROLL = 9         # largest product of the unrolled contracted sizes


def einsum(spec, *operands, barrier=False):
    """
    jnp.einsum(spec, *operands), faster on GPUs for contractions over
    small dimensions: there jnp.einsum lowers to batched matrix products
    (cuBLAS), 3-9x slower in double precision and possibly TF32 in single
    precision. Instead the result is a sum of broadcast products, one
    per value of the contracted indices of size <= 9 in all (larger
    contracted indices are summed after the product), e.g.

        einsum("nij,njm->nim", D, X)    # node blocks times columns
        einsum("gij,gjk->gik", A, B)    # 3x3 tensors of many points

    Unrolled when both operands have an index of their own in the
    output; otherwise (a matrix-vector product such as "nij,nj->ni",
    large contracted indices only, one operand, repeated indices, an
    implicit output) it is jnp.einsum. More than two operands are
    contracted pairwise, left to right. 'barrier' (unrolled only): an
    optimization barrier on the operands, so XLA does not fuse their
    producer (e.g. b - A x) into each of the products, recomputing it.
    """
    if "->" not in spec or len(operands) < 2:
        return jnp.einsum(spec, *operands)
    operands = [jnp.asarray(x) for x in operands]
    labels, out = _labels(spec, operands)
    if labels is None:
        return jnp.einsum(spec, *operands)
    x, lx = operands[0], labels[0]
    for i in range(1, len(operands)):
        later = "".join(labels[i + 1:]) + out
        keep = "".join(dict.fromkeys(c for c in lx + labels[i]
                                     if c in later))
        x, lx = _pair(lx, x, labels[i], operands[i], keep, barrier), keep
    if lx != out:
        x = jnp.transpose(x, [lx.index(c) for c in out])
    return x


def _labels(spec, operands):
    """Labels of the operands and of the output with '...' expanded to
    letters not in spec; (None, None) if unsupported."""
    spec = spec.replace(" ", "")
    ins, out = spec.split("->")
    terms = ins.split(",")
    if len(terms) != len(operands):
        raise ValueError(f"einsum: {len(terms)} terms in {spec!r}, "
                         f"{len(operands)} operands")
    free = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            if c not in spec]
    nell = max((x.ndim - len(t) + 3 for t, x in zip(terms, operands)
                if "..." in t), default=0)
    ell = "".join(free[:nell])
    labels = []
    for t, x in zip(terms, operands):
        if "..." in t:
            n = x.ndim - len(t) + 3
            t = t.replace("...", ell[nell - n:] if n else "")
        if len(t) != x.ndim or len(set(t)) != len(t):
            return None, None
        labels.append(t)
    out = out.replace("...", ell)
    if len(set(out)) != len(out) or not set(out) <= set("".join(labels)):
        return None, None
    return labels, out


def _pair(la, a, lb, b, out, barrier):
    """Two-operand contraction to the labels 'out' (see einsum)."""
    con = [c for c in la if c in lb and c not in out]
    own_a = any(c in out and c not in lb for c in la)
    own_b = any(c in out and c not in la for c in lb)
    size = {c: max(dict(zip(la, a.shape)).get(c, 1),
                   dict(zip(lb, b.shape)).get(c, 1)) for c in la + lb}
    small, prod = [], 1
    for c in sorted(con, key=size.get):
        if prod * size[c] <= _UNROLL:
            small.append(c)
            prod *= size[c]
    if con and not (small and own_a and own_b):
        return jnp.einsum(f"{la},{lb}->{out}", a, b)
    a, la = _sum_lone(a, la, lb + out)
    b, lb = _sum_lone(b, lb, la + out)
    if barrier and small:           # one each: transposable (reverse mode)
        a = jax.lax.optimization_barrier(a)
        b = jax.lax.optimization_barrier(b)
    full = "".join(dict.fromkeys(c for c in la + lb if c not in small))

    def view(lbl, x, fixed):
        x = x[tuple(min(fixed[c], x.shape[i] - 1) if c in fixed else
                    slice(None) for i, c in enumerate(lbl))]
        rest = [c for c in lbl if c not in fixed]
        x = jnp.transpose(x, [rest.index(c) for c in full if c in rest])
        dims = dict(zip([c for c in full if c in rest], x.shape))
        return x.reshape([dims.get(c, 1) for c in full])

    total = None
    for vals in itertools.product(*[range(size[c]) for c in small]):
        fixed = {c: v for c, v in zip(small, vals)}
        t = view(la, a, fixed) * view(lb, b, fixed)
        total = t if total is None else total + t
    big = tuple(i for i, c in enumerate(full) if c not in out)
    if big:
        total = total.sum(big)
        full = "".join(c for c in full if c in out)
    total = jnp.broadcast_to(total, [size[c] for c in full])
    if full != out:
        total = jnp.transpose(total, [full.index(c) for c in out])
    return total


def _sum_lone(x, lbl, other):
    """Sum the indices of x found neither in 'other' labels."""
    axes = tuple(i for i, c in enumerate(lbl) if c not in other)
    if not axes:
        return x, lbl
    return x.sum(axes), "".join(c for c in lbl if c in other)


def compilation_cache(path=None):
    """
    Enable JAX's persistent compilation cache.

    JAX compiles each new program before it runs. With the cache, the
    compiled programs are stored on disk and reused by later runs, which
    then skip most of the compilation. It is called at the start of a
    script; studies (:class:`~fempy.application.Study`) enable it by
    default.

    Parameters
    ----------
    path : str or path-like, optional
        The directory of the cache. By default
        ``$XDG_CACHE_HOME/fempy/jax``, i.e. ``~/.cache/fempy/jax``.

    Returns
    -------
    str
        The directory.

    Notes
    -----
    Small programs are cached too, while JAX by default skips those
    compiled in less than a second, i.e. almost all of fempy's. The
    entries are keyed by the program, the version of JAX and the device,
    so that the directory can be deleted at any time. The cache takes
    effect also after programs have been compiled. Processes running at
    the same time can share the directory, since the entries are written
    atomically.

    Examples
    --------
    >>> import fempy
    >>> fempy.compilation_cache()                   # doctest: +SKIP
    '/home/user/.cache/fempy/jax'
    """
    import os
    if path is None:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache")
        path = os.path.join(base, "fempy", "jax")
    path = os.fspath(path)
    _atomic_cache_writes()
    if jax.config.jax_compilation_cache_dir != path:
        from jax.experimental.compilation_cache import compilation_cache
        jax.config.update("jax_compilation_cache_dir", path)
        compilation_cache.reset_cache()     # (used from the next compile)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return path


_ATOMIC = False     # (the cache writes atomic: _atomic_cache_writes)


def _atomic_cache_writes():
    """
    JAX writes a cache entry directly to its file (without a size limit,
    which would add locking but makes the cache many times slower), so
    processes compiling the same program at the same time can interleave
    their writes and corrupt the entry. Write to a temporary file and
    rename it instead (atomic): readers see no entry or a complete one.
    Patches a private JAX function; skipped if it has changed. Returns
    whether the writes are atomic.
    """
    global _ATOMIC
    if _ATOMIC:
        return True
    import os
    try:
        from jax._src import lru_cache
        cls, suffix = lru_cache.LRUCache, lru_cache._CACHE_SUFFIX
        original = cls.put
    except (ImportError, AttributeError):
        return False

    def put(self, key, val):
        if getattr(self, "eviction_enabled", True) or not key:
            return original(self, key, val)
        path = self.path / f"{key}{suffix}"
        if path.exists():
            return
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(val)
        try:
            os.replace(tmp, path)
        except PermissionError:
            # Windows: another process has the entry open (written by it)
            tmp.unlink(missing_ok=True)
            if not path.exists():
                raise

    cls.put = put
    _ATOMIC = True
    return True
