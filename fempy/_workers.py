"""
Process workers of Study.run and Study.workers (design:
docs/design/application-design.md, section 8, step 6): spawned processes, each
pinned to its cores (Linux; and given a GPU of its own: gpus) and building the
application once; the parent hands out one task at a time to each idle
worker (a point, or a batch of points run together:
Application.run_batch) and alone appends to the study's index (one
writer, no locks). A Pool keeps its workers between runs. After each
task a worker gives the free memory of malloc back to the system
(glibc). Application.fit_batch(gpus=...): fit_by_workers, the problems
dealt to workers in turn, each fitting its share as fit_batch does.
"""

import collections
import contextlib
import functools
import os
import pickle
import signal
import sys
import time
import traceback

import jax

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_TRIM_FREE = 64 << 20           # free bytes in malloc's arenas worth a trim


@functools.cache
def _malloc():
    """glibc's (malloc_trim, mallinfo2) by ctypes (mallinfo2: None before
    glibc 2.33); None elsewhere (macOS, musl)."""
    import ctypes
    try:
        libc = ctypes.CDLL(None)
        trim = libc.malloc_trim
    except (OSError, AttributeError, TypeError):
        return None
    trim.argtypes, trim.restype = [ctypes.c_size_t], ctypes.c_int

    class Mallinfo2(ctypes.Structure):
        _fields_ = [(n, ctypes.c_size_t) for n in (
            "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks",
            "fsmblks", "uordblks", "fordblks", "keepcost")]
    info = getattr(libc, "mallinfo2", None)
    if info is not None:
        info.argtypes, info.restype = [], Mallinfo2
    return trim, info


def _release_memory(threshold=_TRIM_FREE):
    """
    Give the free memory of malloc's arenas back to the system (glibc's
    malloc_trim) when more than 'threshold' bytes of it are free. What a
    task freed stays in the arenas otherwise, fragmented, below blocks
    still in use: a worker stays at its peak between the tasks, and the
    next task's peak comes out higher. True: trimmed, False: too little
    free, None: not glibc.
    """
    m = _malloc()
    if m is None:
        return None
    trim, info = m
    if info is not None and info().fordblks <= threshold:
        return False
    trim(0)
    return True


def _affinity():
    """The CPUs this process may run on (where the system does not tell,
    as on Windows and macOS: all of them)."""
    try:
        return set(os.sched_getaffinity(0))
    except AttributeError:
        return set(range(os.cpu_count() or 1))


def _pin(cpus):
    """This process pinned to 'cpus' (Linux; elsewhere a worker is not
    pinned, only its threads are as many as its cpus)."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)


def _pending(conn):
    """Whether a message of a worker waits in 'conn' (False once the
    worker's end is closed: on Windows poll raises BrokenPipeError then,
    on Linux recv raises EOFError)."""
    try:
        return conn.poll()
    except OSError:
        return False


def _cpulist(text):
    """The CPUs of a list as sysfs writes it ("0-23,48-71")."""
    out = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


def _siblings(cpu):
    """The logical CPUs of cpu's physical core (hyperthread siblings)."""
    fn = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(fn) as f:
            return _cpulist(f.read())
    except OSError:
        return frozenset([cpu])


def _cpus(cpus=None, where="Study.run"):
    """The CPUs for workers, checked: 'cpus', or the first logical CPU
    of each physical core in this process's affinity mask."""
    if cpus is None:
        seen, cpus = set(), []
        for c in sorted(_affinity()):
            s = _siblings(c)
            if s not in seen:
                seen.add(s)
                cpus.append(c)
    cpus = [int(c) for c in cpus]
    if len(set(cpus)) != len(cpus):
        raise ValueError(f"{where}: repeated cpus {cpus}")
    if not cpus:
        raise ValueError(f"{where}: no cpus")
    return cpus


def core_sets(workers, threads, cpus=None, where="Study.run"):
    """
    The CPUs of each worker: 'threads' of 'cpus' each (default: the first
    logical CPU of each physical core in this process's affinity mask;
    threads None: an even share of them, at least one); workers None: as
    many as there are CPUs for (threads None: one each). More workers x
    threads than CPUs: they share them (in turn; a warning).
    """
    if threads is not None:
        threads = int(threads)
        if threads < 1:
            raise ValueError(f"{where}: threads >= 1, got {threads}")
    cpus = _cpus(cpus, where)
    if workers is None:
        workers = max(1, len(cpus) // (threads or 1))
    workers = int(workers)
    if workers < 1:
        raise ValueError(f"{where}: workers >= 1, got {workers}")
    if threads is None:
        threads = max(1, len(cpus) // workers)
    n = workers * threads
    if n > len(cpus):
        import warnings
        warnings.warn(f"{where}: {workers} workers x {threads} threads "
                      f"share the {len(cpus)} cores {cpus}", stacklevel=3)
    seq = [cpus[i % len(cpus)] for i in range(n)]
    return [sorted(set(seq[i * threads:(i + 1) * threads]))
            for i in range(workers)]


def _gpu_near_cpus(gpus):
    """
    For each GPU index of 'gpus' (among this process's GPUs) the CPUs
    near it (its PCI device's local_cpulist: its NUMA node), found by
    nvidia-smi (index, UUID and bus id; its index is CUDA's order for
    GPUs of one model) through CUDA_VISIBLE_DEVICES; None where not
    known. {} without nvidia-smi.
    """
    import subprocess
    try:
        got = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    if got.returncode:
        return {}
    bus = {}
    for line in got.stdout.splitlines():
        row = [x.strip() for x in line.split(",")]
        if len(row) == 3:
            bus[row[0]] = bus[row[1]] = row[2]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = None if visible is None else [
        v.strip() for v in visible.split(",") if v.strip()]
    out = {}
    for g in set(gpus):
        dev = str(g) if ids is None else ids[g] if g < len(ids) else None
        b = bus.get(dev)
        out[g] = None
        if b:
            dom, _, rest = b.partition(":")
            fn = f"/sys/bus/pci/devices/{dom[-4:]}:{rest}".lower()
            try:
                with open(fn + "/local_cpulist") as f:
                    out[g] = _cpulist(f.read())
            except (OSError, ValueError):
                pass
    return out


def gpu_core_sets(on, threads, cpus=None, where="Study.run"):
    """
    The CPUs of each GPU worker (on: its GPU), as many as core_sets
    gives it (threads None: an even share), each taking first the CPUs
    near its GPU (its NUMA node: _gpu_near_cpus) of all those given
    (not only the ones core_sets uses: e.g. 12 workers of 2 on 32
    cores, a GPU's 8 among the 8 left), then free ones; core_sets'
    order where that is not known or the workers share the CPUs.
    """
    sets = core_sets(len(on), threads, cpus, where)
    pool = [c for s in sets for c in s]
    near = _gpu_near_cpus(on)
    if len(set(pool)) < len(pool) or not any(near.get(g) for g in on):
        return sets
    free, out = _cpus(cpus, where), [[] for _ in on]
    for w, g in enumerate(on):              # (its GPU's first)
        mine = near.get(g) or ()
        for c in [c for c in free if c in mine][:len(sets[w])]:
            out[w].append(c)
            free.remove(c)
    for w in range(len(on)):                # (then the free ones)
        while len(out[w]) < len(sets[w]):
            out[w].append(free.pop(0))
    return [sorted(s) for s in out]


def gpu_sets(gpus, workers=None, where="Study.run"):
    """
    The GPU of each worker, an index among this process's GPUs (those of
    CUDA_VISIBLE_DEVICES if set): gpus n - the first n, one worker each;
    a list - a worker per entry ([0, 0, 1, 1]: two on each of GPUs 0 and
    1); workers n: n workers in turn over the GPUs listed. None: no GPUs
    (gpus None).
    """
    import numbers

    def whole(g):
        return isinstance(g, numbers.Integral) and not isinstance(g, bool)
    if gpus is None:
        return None
    if whole(gpus):
        if gpus < 1:
            raise ValueError(f"{where}: gpus >= 1, got {gpus}")
        gpus = list(range(int(gpus)))
    else:
        try:
            got = list(gpus)
        except TypeError:
            got = None
        if got is None or not all(whole(g) for g in got):
            raise ValueError(f"{where}: gpus a number of GPUs or a list "
                             f"of their indices, got {gpus!r}")
        gpus = [int(g) for g in got]
    if not gpus or min(gpus) < 0:
        raise ValueError(f"{where}: gpus, indices >= 0, got {gpus}")
    if workers is not None:
        workers = int(workers)
        if workers < 1:
            raise ValueError(f"{where}: workers >= 1, got {workers}")
        one = list(dict.fromkeys(gpus))
        gpus = [one[i % len(one)] for i in range(workers)]
    return gpus


def _gpu_env(gpu, share, where="Study.run"):
    """
    The environment of a worker on GPU 'gpu' (an index among this
    process's GPUs) shared by 'share' workers: that GPU alone visible
    (CUDA_VISIBLE_DEVICES), JAX on its default platform (JAX_PLATFORMS
    of this process, e.g. cpu, not passed on), JAX's memory fraction
    (XLA_PYTHON_CLIENT_MEM_FRACTION of this process, default 0.75)
    divided among them.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        dev = str(gpu)
    else:
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        if gpu >= len(ids):
            raise ValueError(f"{where}: GPU {gpu}, but this process "
                             f"sees {len(ids)} (CUDA_VISIBLE_DEVICES="
                             f"{visible!r})")
        dev = ids[gpu]
    frac = float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", 0.75))
    return {"CUDA_VISIBLE_DEVICES": dev, "JAX_PLATFORMS": None,
            "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{frac / share:.4g}"}


def _check_parent_gpu(where="Study.run"):
    """A warning if this process holds the memory of its GPUs (JAX on
    the GPU preallocates 75% of each), which GPU workers need."""
    if jax.default_backend() != "gpu" or os.environ.get(
            "XLA_PYTHON_CLIENT_PREALLOCATE", "").lower() in ("false", "0") \
            or os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") == "platform":
        return
    import warnings
    warnings.warn(f"{where}: this process runs JAX on the GPU and holds "
                  "most of the GPUs' memory (JAX's preallocation), which "
                  "the GPU workers need: start it with JAX_PLATFORMS=cpu "
                  "(it runs no points itself) or "
                  "XLA_PYTHON_CLIENT_PREALLOCATE=false", stacklevel=4)


def _check_spawnable(app, where="Study.run"):
    """Error unless a spawned process can make the application again: its
    class importable, its options picklable."""
    cls = type(app)
    try:
        pickle.loads(pickle.dumps((cls, app.options)))
    except Exception as e:
        raise ValueError(
            f"{where}: workers make the application again from its class "
            f"and options: {cls.__qualname__} (module {cls.__module__}) "
            f"and {app.options!r} cannot be passed to another process "
            f"(define the class at module level): {e}") from None
    if cls.__module__ == "__main__" and not getattr(
            sys.modules["__main__"], "__file__", None):
        raise ValueError(
            f"{where}: workers cannot import {cls.__qualname__} from an "
            "interactive session: define it in a module or script")


def _worker_caches(n):
    """The compilation cache of each of n workers: this process's
    (shared: fempy writes its entries atomically; else a directory per
    worker), None without one."""
    cache = jax.config.jax_compilation_cache_dir
    if not cache:
        return [None] * n
    from fempy._jax import _atomic_cache_writes
    shared = _atomic_cache_writes()
    return [cache if shared else os.path.join(cache, f"worker-{i}")
            for i in range(n)]


def _worker_env(cpus, cache, extra):
    """The environment of a worker on 'cpus' (JAX on the CPU, threads
    as many as its cores; its cache), updated by 'extra' (a GPU's)."""
    return {"JAX_PLATFORMS": "cpu", "JAX_COMPILATION_CACHE_DIR": cache,
            **{k: str(len(cpus)) for k in _THREAD_VARS}, **extra}


@contextlib.contextmanager
def _pinned(cpus, env):
    """This thread's affinity and the environment set while a worker is
    started (the child inherits both before it imports anything)."""
    old_cpus = _affinity()
    old_env = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _pin(cpus)
        yield
    finally:
        _pin(old_cpus)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _worker(cpus, gpu, cls, options, path, free, fixed, bounds, cache,
            conn):
    """A worker: builds the application (on its GPU: gpu not None, its
    environment set by the parent), then does the tasks it gets ((job,
    items, batched): items (key, params) of the points; None: stop): job
    None their runs (Study._run_task: their outputs files written; sends
    back ('done', [(entry, result)])), else their Jacobians (job: spec,
    its key, mode; Study._jac_task: their files written, batched:
    together; sends back ('done', [(entry, run entry or None)])); then
    the free memory back to the system."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # (the parent stops it)
    _pin(cpus)
    try:
        if cache:
            from fempy._jax import compilation_cache
            compilation_cache(cache)
        from fempy.application import Study
        st = Study(cls(**options), path, free, fixed, bounds=bounds)
        if gpu is not None and jax.default_backend() != "gpu":
            raise RuntimeError(
                f"no GPU for JAX: its backend {jax.default_backend()!r} "
                f"(CUDA_VISIBLE_DEVICES="
                f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        return
    conn.send(("ready", os.getpid()))
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):     # (the parent's end closed)
            return
        if task is None:
            return
        job, items, batched = task
        if job is None:                 # runs
            out = st._run_task(items)
        else:                           # Jacobians (spec, its key, mode)
            out = st._jac_task(items, job, batched)
        conn.send(("done", out))
        del out, task, items            # (freed before the trim)
        _release_memory()               # (after the reply: off its wall)


class _Slot:
    """A worker's place: its CPUs, GPU (None: none), environment, cache,
    process and the points of the task it holds ([(index, key, point)]
    or None: idle)."""

    def __init__(self, cpus, cache, gpu=None, env=None):
        self.cpus, self.cache, self.gpu = cpus, cache, gpu
        self.env = dict(env or {})
        self.proc = self.conn = self.task = self.t0 = None
        self.ready = False


class Pool:
    """
    Workers of a study kept between its runs (Study.workers): started as
    the points need them, idle workers wait for the next run (compiled);
    close() stops them.
    """

    def __init__(self, study, workers=None, threads=None, cpus=None,
                 timeout=None, gpus=None):
        _check_spawnable(study.app)
        import multiprocessing as mp
        self.study, self.timeout = study, timeout
        on = gpu_sets(gpus, workers)
        if on is None:                  # (CPU workers: a thread each)
            sets = core_sets(workers, 1 if threads is None else threads,
                             cpus)
            on, envs = [None] * len(sets), [{}] * len(sets)
        else:                           # (an even share, near its GPU)
            sets = gpu_core_sets(on, threads, cpus)
            envs = [_gpu_env(g, on.count(g)) for g in on]
            _check_parent_gpu()
        self.slots = [_Slot(c, k, g, e) for c, k, g, e in zip(
            sets, _worker_caches(len(sets)), on, envs)]
        self._ctx = mp.get_context("spawn")

    def __repr__(self):
        live = sum(s.proc is not None for s in self.slots)
        gpus = [s.gpu for s in self.slots if s.gpu is not None]
        on = f", GPUs {gpus}" if gpus else ""
        return f"Pool({len(self.slots)} workers{on}, {live} running)"

    def pids(self):
        """The process ids of the running workers (None: not started)."""
        return [None if s.proc is None else s.proc.pid for s in self.slots]

    def _start(self, s):
        st = self.study
        parent, child = self._ctx.Pipe()
        env = _worker_env(s.cpus, s.cache, s.env)
        proc = self._ctx.Process(
            target=_worker, daemon=True,
            args=(s.cpus, s.gpu, type(st.app), st.app.options, st.path,
                  st.free, st.fixed, st.bounds, s.cache, child))
        with _pinned(s.cpus, env):
            proc.start()        # (failed: the slot stays empty)
        s.proc = proc
        child.close()
        s.conn, s.ready, s.task = parent, False, None

    def _stop(self, s, kill=False):
        if s.proc is None:
            return
        if not kill:
            try:
                s.conn.send(None)
            except OSError:
                pass
            s.proc.join(5)
        if s.proc.is_alive():
            s.proc.terminate()
            s.proc.join(5)
            if s.proc.is_alive():
                s.proc.kill()
                s.proc.join()
        s.conn.close()
        s.proc = s.conn = s.task = None

    def close(self):
        """Stop the workers."""
        for s in self.slots:
            self._stop(s, kill=s.task is not None)

    def run(self, todo, verbose=False, job=None, timeout=None,
            batch=None):
        """The points 'todo' run by the workers, each stored as it
        finishes: their Results in order (job: a Jacobian's (spec, its
        key, mode), see Study.jacobians: their index entries; timeout:
        for a task, None: the pool's; batch=B: a task B points together,
        Application.run_batch / jacobian_batch, stored as it finishes).
        An exception (also KeyboardInterrupt) stops the workers."""
        try:
            return self._run(todo, verbose, job, timeout, batch)
        except BaseException:
            self.close()
            raise

    def _run(self, todo, verbose, job, timeout, batch):
        from multiprocessing.connection import wait
        study = self.study
        if timeout is None:
            timeout = self.timeout
        where = "Study.run" if job is None else "Study.jacobians"
        size = 1 if batch is None else int(batch)
        batched = size > 1
        items = list(enumerate(todo))
        queue = collections.deque(items[j:j + size]
                                  for j in range(0, len(items), size))
        results = [None] * len(todo)
        ndone = 0

        def give(s):
            if queue:
                task = [(i, study.key(p), p) for i, p in queue.popleft()]
                s.conn.send((job, [(k, study.params(p)) for _, k, p in task],
                             batched))
                s.task, s.t0 = task, time.monotonic()
            else:
                s.task = None           # (idle: waits for the next run)

        def store(s, item, r, entry=None):
            """A point of s's task done: r its Result (job: its
            Jacobian's entry; entry: the index entry of its run, if
            stored)."""
            nonlocal ndone
            i, k, p = item
            if job is None:
                if entry is None:
                    entry = study._save(k, r)
                study._append(entry)
                status, wall, what = r.status, r.wall, ""
            else:                       # (r: the Jacobian's entry)
                study._append(r, "jacobians.jsonl")
                if entry is not None:   # (its run, of the same pass)
                    study._append(entry)
                status, wall, what = r["status"], r["wall"], "jacobian "
            results[i] = r
            ndone += 1
            if verbose:
                on = "" if s.gpu is None else f", GPU {s.gpu}"
                print(f"Study: {what}{ndone}/{len(todo)} {status} "
                      f"({wall:.1f} s, cpus {s.cpus}{on}) {p}")

        def handle(s, msg):
            if msg[0] == "ready":
                s.ready = True
                s.t0 = time.monotonic()     # (the timeout: from now)
            elif msg[0] == "error":
                raise RuntimeError(f"{where}: a worker could not make "
                                   f"the application:\n{msg[1]}")
            elif msg[0] == "done":
                for item, (a, b) in zip(s.task, msg[1]):
                    if job is None:     # (a: the entry, b: the Result)
                        store(s, item, b, a)
                    else:               # (a: the Jacobian's, b: the run's)
                        store(s, item, a, b)
                give(s)

        def lose(s, message):
            """s's process is gone: the points of its task errors, a new
            worker if points wait."""
            if s.task is not None:
                if not s.ready:
                    raise RuntimeError(f"{where}: a worker {message} "
                                       "while making the application")
                wall = time.monotonic() - s.t0
                for item in s.task:
                    store(s, item, study._lost(item[2], message, wall)
                          if job is None else
                          study._jac_lost(item[2], job, message, wall))
            s.conn.close()
            s.proc = s.conn = s.task = None
            if queue:
                self._start(s)
                give(s)

        for s in self.slots:            # (died while idle: started again)
            if s.proc is not None and not s.proc.is_alive():
                s.proc.join()
                s.conn.close()
                s.proc = s.conn = None
        for s in self.slots:            # idle workers first, then new ones
            if queue and s.proc is not None:
                give(s)
        for s in self.slots:
            if queue and s.proc is None:
                self._start(s)
                give(s)
        while any(s.task is not None for s in self.slots):
            live = [s for s in self.slots if s.proc is not None]
            wait_for = None
            if timeout is not None:
                busy = [s.t0 + timeout for s in live
                        if s.ready and s.task is not None]
                if busy:
                    wait_for = max(0.0, min(busy) - time.monotonic())
            got = set(wait([s.conn for s in live] +
                           [s.proc.sentinel for s in live], wait_for))
            for s in live:
                if s.conn in got:
                    try:
                        handle(s, s.conn.recv())
                    except (EOFError, OSError):
                        pass            # (the sentinel tells)
            for s in live:
                if s.proc is not None and s.proc.sentinel in got:
                    while _pending(s.conn):
                        try:
                            handle(s, s.conn.recv())
                        except (EOFError, OSError):
                            break
                    s.proc.join()
                    lose(s, f"died (exit code {s.proc.exitcode})")
            if timeout is not None:
                now = time.monotonic()
                for s in self.slots:
                    if s.proc is not None and s.ready and \
                            s.task is not None and now - s.t0 > timeout:
                        s.proc.kill()
                        s.proc.join()
                        lose(s, f"timeout after {timeout:g} s")
        return results


# ### Fits (Application.fit_batch(gpus=...), Application.workers)
def _fit_worker(cpus, gpu, cls, options, cache, conn):
    """A fit worker: makes the application (on its GPU: gpu not None,
    its environment set by the parent; ('ready',) then, ('error',
    traceback) if it could not), then does the tasks it gets ((spec,
    items): items (i, problem), spec: output, free, batch, pad, the
    common arguments; None: stop): fits its problems by fit_batch in
    this process, sending ('done', i, Fit or exception) as each ends,
    then ('end',) (('error', traceback): it failed outside its fits);
    then the free memory back to the system."""
    import threading
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # (the parent stops it)
    _pin(cpus)
    try:
        if cache:
            from fempy._jax import compilation_cache
            compilation_cache(cache)
        app = cls(**options)
        if gpu is not None and jax.default_backend() != "gpu":
            raise RuntimeError(
                f"no GPU for JAX: its backend {jax.default_backend()!r} "
                f"(CUDA_VISIBLE_DEVICES="
                f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        return
    conn.send(("ready",))
    lock = threading.Lock()
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):     # (the parent's end closed)
            return
        if task is None:
            return
        (output, free, batch, pad, common), items = task

        def report(j, r, items=items):
            r = _sendable(r)
            with lock:
                conn.send(("done", items[j][0], r))
        try:
            problems, free, wrt, args, opts = app._fit_batch_args(
                output, [q for _, q in items], free, batch, pad,
                dict(common))
            app._fit_batch(output, problems, free, batch, pad, args, opts,
                           wrt, report)
            msg = ("end",)
        except BaseException:
            msg = ("error", traceback.format_exc())
        with lock:
            conn.send(msg)
        del task, items, report         # (freed before the trim)
        _release_memory()


def _sendable(r):
    """A fit's result for the parent: a Fit, or its exception with this
    worker's traceback as a note (as a RuntimeError of its text if it
    does not pickle)."""
    if not isinstance(r, BaseException):
        return r
    tb = "".join(traceback.format_exception(r))
    try:
        pickle.loads(pickle.dumps(r))
    except Exception:
        r = RuntimeError(f"{type(r).__name__}: {r}")
    r.add_note(f"(in a fit worker, pid {os.getpid()})\n{tb}")
    return r


class FitPool:
    """
    Fit workers of an application (Application.workers,
    fit_batch(gpus=...)): gpus as gpu_sets (an entry None: a worker on
    the CPU), each worker pinned to its cores (near its GPU) and making
    the application once, started as fits need them and kept between
    the calls of fit(); close() stops them.
    """

    def __init__(self, app, gpus, cpus=None):
        self.app = app
        self.where = where = f"{type(app).__name__}.fit_batch"
        _check_spawnable(app, where)
        on = gpus if isinstance(gpus, list) and None in gpus else \
            gpu_sets(gpus, where=where)
        sets = core_sets(len(on), None, cpus, where) if None in on else \
            gpu_core_sets(on, None, cpus, where)
        if any(g is not None for g in on):
            _check_parent_gpu(where)
        self.slots = [_Slot(c, k, g, {} if g is None else _gpu_env(
            g, on.count(g), where))
            for c, k, g in zip(sets, _worker_caches(len(on)), on)]
        import multiprocessing as mp
        self._ctx = mp.get_context("spawn")

    def __repr__(self):
        live = sum(s.proc is not None for s in self.slots)
        gpus = [s.gpu for s in self.slots]
        return f"FitPool({len(self.slots)} workers, GPUs {gpus}, " \
            f"{live} running)"

    def pids(self):
        """The process ids of the running workers (None: not started)."""
        return [None if s.proc is None else s.proc.pid for s in self.slots]

    def _start(self, s):
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_fit_worker, daemon=True,
            args=(s.cpus, s.gpu, type(self.app), self.app.options, s.cache,
                  child))
        with _pinned(s.cpus, _worker_env(s.cpus, s.cache, s.env)):
            proc.start()
        child.close()
        s.proc, s.conn, s.ready, s.task = proc, parent, False, None

    def _stop(self, s):
        if s.proc is None:
            return
        try:
            s.conn.send(None)
        except OSError:
            pass
        s.proc.join(5)
        if s.proc.is_alive():
            s.proc.terminate()
            s.proc.join(5)
            if s.proc.is_alive():
                s.proc.kill()
                s.proc.join()
        s.conn.close()
        s.proc = s.conn = s.task = None

    def close(self):
        """Stop the workers."""
        for s in self.slots:
            self._stop(s)

    def fit(self, spec, problems):
        """
        The problems fitted by the workers, dealt in turn (problem i to
        worker i mod k; spec: output, free, batch, pad, the common
        arguments), each its share by fit_batch: per problem its Fit or
        exception, in order. A worker that cannot make the application
        or fails outside its fits: a RuntimeError (the workers stopped);
        one that dies: an exception for each of its fits not done (a
        new one at the next call). An exception (also KeyboardInterrupt)
        stops the workers.
        """
        if not problems:
            return []
        try:
            pickle.loads(pickle.dumps((spec, problems)))
        except Exception as e:
            raise ValueError(f"{self.where}: the problems and the common "
                             f"arguments go to the workers, they must "
                             f"pickle (functions at module level): {e}") \
                from None
        try:
            return self._fit(spec, problems)
        except BaseException:
            self.close()
            raise

    def _fit(self, spec, problems):
        from multiprocessing.connection import wait
        k = min(len(self.slots), len(problems))
        results, used = [None] * len(problems), self.slots[:k]
        for w, s in enumerate(used):
            if s.proc is not None and not s.proc.is_alive():
                s.proc.join()               # (died while idle)
                s.conn.close()
                s.proc = s.conn = None
            if s.proc is None:
                self._start(s)
            share = list(range(w, len(problems), k))
            s.conn.send((spec, [(i, problems[i]) for i in share]))
            s.task = set(share)
        live = list(used)
        while live:
            got = set(wait([s.conn for s in live] +
                           [s.proc.sentinel for s in live]))
            for s in list(live):
                done = False
                if s.conn in got or s.proc.sentinel in got:
                    while _pending(s.conn):
                        try:
                            msg = s.conn.recv()
                        except (EOFError, OSError):
                            break
                        if msg[0] == "done":
                            results[msg[1]] = msg[2]
                            s.task.discard(msg[1])
                        elif msg[0] == "error":
                            raise RuntimeError(f"{self.where}: a worker "
                                               f"failed:\n{msg[1]}")
                        elif msg[0] == "end":
                            done = True
                        else:               # ('ready',)
                            s.ready = True
                if done:
                    s.task = None
                    live.remove(s)
                elif s.proc.sentinel in got:
                    s.proc.join()
                    for i in s.task:
                        results[i] = RuntimeError(
                            f"{self.where}: its worker died (exit code "
                            f"{s.proc.exitcode})")
                    s.conn.close()
                    s.proc = s.conn = s.task = None
                    live.remove(s)
        return results


def fit_by_workers(app, spec, problems, gpus, cpus=None):
    """Application.fit_batch(gpus=...): the problems fitted by a
    FitPool of this call only (see FitPool.fit)."""
    if not problems:
        return []
    pool = FitPool(app, gpus, cpus)
    try:
        return pool.fit(spec, problems)
    finally:
        pool.close()
