"""fempy's files: NPZ archives with JSON metadata (fempy._archive)."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import __version__, _archive, nField, shapes


def test_encode_decode():
    v = {"a": (1, 2.5, None, True, "x"), "b": [np.float64(0.5),
                                               np.int32(3)],
         "c": {1: "one", (2, 3): [np.arange(3)]},
         "d": jnp.ones((2, 2)), "nan": float("nan")}
    arrays = {"a0": np.zeros(1)}           # names taken are skipped
    e = _archive.encode(v, arrays)
    assert set(arrays) == {"a0", "a1", "a2"}
    w = _archive.decode(json.loads(json.dumps(e)), arrays)
    assert w["a"] == (1, 2.5, None, True, "x")
    assert w["b"] == [0.5, 3] and type(w["b"][1]) is int
    assert w["c"][1] == "one" and np.array_equal(w["c"][(2, 3)][0],
                                                 np.arange(3))
    assert isinstance(w["d"], np.ndarray) and np.all(w["d"] == 1)
    assert np.isnan(w["nan"])
    x = np.arange(5.0)                      # the same array: stored once
    arrays = {}
    e = _archive.encode({"a": x, "b": [x, x.copy()]}, arrays)
    assert len(arrays) == 2 and e["@dict"]["a"] == e["@dict"]["b"][0]
    d = shapes.rectangle()
    for bad in (len, object(), nField(d)):
        with pytest.raises(TypeError, match="plain data"):
            _archive.encode({"x": bad}, {})
    with pytest.raises(ValueError, match="unknown entry"):
        _archive.decode({"@what": 1}, {})


def test_save_load(tmp_path):
    path = tmp_path / "x.dat"                    # the name is kept
    _archive.save(path, "fempy.test", 2, {"n": 3}, {"x": np.arange(4)})
    arrays, meta = _archive.load(path, {"fempy.test": 2})
    assert np.array_equal(arrays["x"], np.arange(4))
    assert meta == {"n": 3, "format": "fempy.test", "version": 2,
                    "fempy": __version__}
    with np.load(path, allow_pickle=False) as z:  # NumPy alone reads it
        assert json.loads(str(z["__meta__"]))["n"] == 3
    with pytest.raises(ValueError, match="holds 'fempy.test', not 'a' or"):
        _archive.load(path, {"a": 2, "b": 1})
    with pytest.raises(ValueError, match="newer"):
        _archive.load(path, {"fempy.test": 1})
    assert _archive.load(path, {"a": 1, "fempy.test": 2})[1]["n"] == 3
    with pytest.raises(ValueError, match="reserved"):
        _archive.save(path, "f", 1, {}, {"__meta__": np.zeros(1)})
    with pytest.raises(TypeError, match="objects"):
        _archive.save(path, "f", 1, {}, {"x": np.array([None, 1])})
    (tmp_path / "text").write_text("not a zip")
    with pytest.raises(ValueError, match="not an NPZ"):
        _archive.load(tmp_path / "text", {"f": 1})
    np.savez(tmp_path / "plain.npz", x=np.zeros(2))
    with pytest.raises(ValueError, match="no metadata"):
        _archive.load(tmp_path / "plain.npz", {"f": 1})
