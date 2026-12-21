"""
Files of fempy: NumPy NPZ archives (a zip of arrays) with the metadata as
JSON text inside, under the name '__meta__' (the design of spinn's
storage). Loading never unpickles and imports nothing, so it runs no code
from the file, and the content is readable with NumPy alone:

    z = np.load(path)                        # the arrays
    meta = json.loads(str(z["__meta__"]))    # the rest

'meta' always has 'format' (what the file holds, e.g. 'fempy.fields'),
'version' (of that format) and 'fempy' (the version that wrote it).
Nested plain data with arrays goes into the metadata by 'encode' (the
arrays stored apart, referred to by name) and back by 'decode'.
"""

import json
import zipfile

import jax
import numpy as np

META = "__meta__"


def _plain(o):
    """JSON fallback: NumPy numbers as Python ones."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"cannot store {o!r} ({type(o).__name__})")


def save(path, fmt, version, meta, arrays=None):
    """Write 'arrays' (name -> array) and 'meta' (JSON data) to the file
    'path' as format 'fmt' of 'version' (the name is kept: NumPy would
    add '.npz')."""
    from fempy import __version__
    meta = dict(meta, format=fmt, version=version, fempy=__version__)
    arrays = {k: np.asarray(v) for k, v in (arrays or {}).items()}
    if META in arrays:
        raise ValueError(f"the name {META!r} is reserved")
    for k, a in arrays.items():
        if a.dtype.hasobject:
            raise TypeError(f"{k}: an array of objects cannot be stored")
    text = json.dumps(meta, default=_plain)
    with open(path, "wb") as f:
        np.savez(f, **arrays, **{META: np.array(text)})


def load(path, formats):
    """
    The arrays (dict) and the metadata of a file written by 'save', of
    one of 'formats': dict format -> the newest version of it this fempy
    reads (meta['format'] tells which).
    """
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path}: not a file of fempy (not an NPZ archive)")
    with np.load(path, allow_pickle=False) as z:
        if META not in z.files:
            raise ValueError(f"{path}: not a file of fempy (no metadata)")
        meta = json.loads(str(z[META]))
        arrays = {k: z[k] for k in z.files if k != META}
    fmt = meta.get("format")
    if fmt not in formats:
        raise ValueError(f"{path} holds {fmt!r}, not "
                         f"{' or '.join(map(repr, formats))}")
    if meta.get("version", 0) > formats[fmt]:
        raise ValueError(f"{path}: {fmt} version {meta['version']} of "
                         f"fempy {meta.get('fempy')}, newer than this fempy "
                         f"reads (version {formats[fmt]})")
    return arrays, meta


def _isarray(v):
    return isinstance(v, (np.ndarray, jax.Array))


def encode(v, arrays, _seen=None):
    """
    v as JSON data; its arrays (NumPy or JAX) go to 'arrays' (name ->
    array) and are referred to by name, an array met again (the same
    object, e.g. the coordinates shared by domains) stored once. Tuples
    and dicts (also with keys other than strings) are marked so that
    'decode' restores them. Plain data only: None, booleans, numbers,
    strings, arrays, lists, tuples and dicts of them; anything else is a
    TypeError.
    """
    seen = {} if _seen is None else _seen   # id(array) -> (name, array)
    if v is None or isinstance(v, (bool, str, int, float)):
        return v
    if isinstance(v, np.generic):
        return v.item()
    if _isarray(v):
        hit = seen.get(id(v))
        if hit is None:
            k = len(arrays)
            while f"a{k}" in arrays:
                k += 1
            arrays[f"a{k}"] = np.asarray(v)
            hit = seen[id(v)] = (f"a{k}", v)  # (v kept: its id stays)
        return {"@array": hit[0]}
    if isinstance(v, tuple):
        return {"@tuple": [encode(x, arrays, seen) for x in v]}
    if isinstance(v, list):
        return [encode(x, arrays, seen) for x in v]
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v):
            return {"@dict": {k: encode(x, arrays, seen)
                              for k, x in v.items()}}
        return {"@items": [[encode(k, arrays, seen), encode(x, arrays, seen)]
                           for k, x in v.items()]}
    raise TypeError(f"cannot store {type(v).__name__} as plain data")


def decode(v, arrays):
    """Inverse of 'encode' (the arrays as NumPy arrays)."""
    if isinstance(v, list):
        return [decode(x, arrays) for x in v]
    if not isinstance(v, dict):
        return v
    if "@array" in v:
        return arrays[v["@array"]]
    if "@tuple" in v:
        return tuple(decode(x, arrays) for x in v["@tuple"])
    if "@dict" in v:
        return {k: decode(x, arrays) for k, x in v["@dict"].items()}
    if "@items" in v:
        return {decode(k, arrays): decode(x, arrays) for k, x in v["@items"]}
    raise ValueError(f"unknown entry in the file: {v!r}")
