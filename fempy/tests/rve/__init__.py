# -*- coding: utf-8 -*-
"""Tests of RVE/SVE homogenization (fempy.rve) and reference data helper."""
import numpy
from fempy.tests import testdata


def assert_reference(fname, values, rtol=1e-6, atol=0., regenerate=False):
    """
    Compare dict of arrays `values` with reference data stored in
    testdata/rve/<fname>. With regenerate=True the reference is rewritten.

    atol is relative to the largest absolute value of each array, so
    near-zero entries (e.g. off-diagonal terms) do not break rtol.
    """
    fname = testdata + 'rve/' + fname
    if regenerate:
        numpy.savez(fname, **values)
        return
    ref = numpy.load(fname)
    assert set(ref.files) == set(values), "reference keys differ"
    for key, val in values.items():
        r = ref[key]
        scale = max(numpy.abs(r).max(), numpy.finfo(float).tiny)
        numpy.testing.assert_allclose(val, r, rtol=rtol,
                                      atol=max(atol, rtol)*scale,
                                      err_msg=key)
