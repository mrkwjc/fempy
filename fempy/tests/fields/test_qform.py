# -*- coding: utf-8 -*-
"""
qform assembly (batched matmul + cached sparsity pattern) is checked
against the reference einsum + coo_matrix implementation.
"""
import pytest
import scipy.sparse
from fempy.backends import np
from fempy.fields.operators import (qform, nabla, operator, onboundary,
                                    small_strain, dot, ongauss, BaseOperator)
from fempy.fields.nfields import nScalar, nVector, nTensor
from fempy.fields.gfields import gField
from fempy.tests import common


def qform_reference(A, u, v=None):
    """Original qform implementation (einsum + coo_matrix)."""
    v = u if v is None else v
    d = A.domain
    A = dot(ongauss(A), d.gvol)
    i = 'abcd'[:u.nfield.sufix]
    j = 'fhyz'[:v.nfield.sufix]
    pq = 'ijklopq'[:u.sufix]
    rs = 'rstuvwx'[:v.sufix]
    A = np.einsum('egm%s%s, eg%s%s -> egm%s%s' % (i, pq, pq, rs, i, rs), u, A)
    k = np.einsum('egm%s%s, egn%s%s -> em%sn%s' % (i, rs, j, rs, i, j), A, v)
    i, j = u.eij(v)
    shape = (u.nfield.nsize, v.nfield.nsize)
    return scipy.sparse.coo_matrix((np.ravel(k), (np.ravel(i), np.ravel(j))),
                                   shape=shape).tocsc()


def random_A(u, v):
    sshape = u.shape[u.prefix:] + v.shape[v.prefix:]
    return gField(u.nfield.domain, np.random.rand(*sshape))


def assert_same(K1, K2):
    assert K1.shape == K2.shape
    assert abs(K1 - K2).max() <= 1e-12 * abs(K2).max()


DOMAINS = {'simple2D': common.Simple2D().domain2D}


def _quadratic_domain():
    from fempy.domain.domain import Surface3D
    from fempy.tests import testdata
    coors = np.loadtxt(testdata + 'paraboloid6n.coors')
    conec = np.loadtxt(testdata + 'paraboloid6n.conec', dtype=int)
    return Surface3D(coors, conec, 'tria6')  # several gauss points


DOMAINS['tria6'] = _quadratic_domain()


def operators(dname='simple2D'):
    d = DOMAINS[dname]
    s, vv, t = nScalar(d), nVector(d), nTensor(d)
    sb, vb = nScalar(d.boundary), nVector(d.boundary)
    return {
        'scalar-nabla': (nabla(s), None),
        'vector-nabla': (nabla(vv), None),
        'vector-small-strain': (small_strain(vv), None),
        'tensor-nabla': (nabla(t), None),
        'scalar-operator': (operator(s), None),
        'vector-operator': (operator(vv), None),
        'boundary-scalar': (operator(sb), None),
        'boundary-vector': (nabla(vb), None),
        **({'subdomain-vector': (nabla(nVector(d['q3+q4'])), None)}
           if dname == 'simple2D' else {}),
        'mixed-u-v': (nabla(vv), operator(vv)),
        'mixed-fields': (nabla(s), operator(vv)),
    }


CASES = [(dn, name) for dn in DOMAINS for name in operators(dn)]


@pytest.mark.parametrize('dname, name', CASES)
def test_qform_matches_reference(dname, name):
    u, v = operators(dname)[name]
    vv = u if v is None else v
    A = random_A(u, vv)  # random, i.e. not symmetric
    assert_same(qform(A, u, v), qform_reference(A, u, v))


def test_quadratic_domain_has_many_gauss_points():
    assert DOMAINS['tria6'].etype.ngauss > 1


def test_qform_result_is_canonical_csc():
    u = nabla(nVector(DOMAINS['simple2D']))
    K = qform(random_A(u, u), u)
    assert scipy.sparse.issparse(K) and K.format == 'csc'
    K2 = K.copy()
    K2.sum_duplicates()
    K2.sort_indices()
    assert (K.indptr == K2.indptr).all() and (K.indices == K2.indices).all()


def test_qform_pattern_is_cached_and_invalidated():
    dd = common.Simple2D().domain2D
    u = nabla(nVector(dd))
    cache = dd.assemble.qform_patterns
    qform(random_A(u, u), u)
    assert len(cache) == 1
    pattern = next(iter(cache.values()))[1]
    qform(random_A(u, u), u)
    assert next(iter(cache.values()))[1] is pattern  # reused
    qform(random_A(nabla(nScalar(dd)), nabla(nScalar(dd))), nabla(nScalar(dd)))
    assert len(cache) == 2  # separate pattern for other field shape
    dd.invalidate_caches()
    assert len(dd.assemble.qform_patterns) == 0


def test_qform_pattern_not_corrupted_by_inplace_structure_changes():
    dd = common.Simple2D().domain2D
    u = nabla(nVector(dd))
    A = random_A(u, u)
    K1 = qform(A, u)
    K1.data[:5] = 0.
    K1.eliminate_zeros()  # modifies K1.indices/indptr in place
    assert_same(qform(A, u), qform_reference(A, u))
