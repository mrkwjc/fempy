# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""

from fempy.backends import  np
import fempy.domain.index as index
from fempy.tests.common import Simple2D
import pytest


class TestHierarchicalIndex(object):
    def create_idx(self):
        idx = index.HierarchicalIndex(10)
        idx2 = index.HierarchicalIndex(idx, range(0, 10, 2))
        idx3 = index.HierarchicalIndex(idx2, range(0, 5, 2))
        idx['idx2'] = idx2.msk
        idx2['idx3'] = idx3.msk
        idx.local['idx_loc'] = slice(0, 10, 3)
        idx2.local['idx2_loc'] = [1, 2, 4]
        idx3.local['idx3_loc'] = [1, 2]
        return idx, idx2, idx3

    def test_index_creation(self):
        idx = index.HierarchicalIndex(10)
        assert idx.parent is None
        assert idx.n == idx.N
        idx2 = index.HierarchicalIndex(10, [1, 2, 4])
        assert idx.parent is None
        assert idx2.n == 3
        assert idx2.N == 10
        assert np.allclose(idx2.lst, [1, 2, 4])
        idx3 = index.HierarchicalIndex(idx2, [1, 2])
        assert idx3.parent is idx2
        assert len(idx3.levels) == 2
        assert idx3.levels[0] == idx
        assert idx3.levels[-1] == idx2

    def test_index_masks(self):
        idx, idx2, idx3 = self.create_idx()
        allc = np.allclose
        assert allc(np.nonzero(idx['idx2'])[0], [0, 2, 4, 6, 8])
        assert allc(np.nonzero(idx['idx3'])[0], [0, 4, 8])
        assert allc(np.nonzero(idx2['idx3'])[0], [0, 2, 4])
        assert allc(idx3['idx_loc'], [True, False, False])
        assert allc(idx3['idx2_loc'], [False, True, True])
        assert allc(np.nonzero(idx['idx_loc'])[0], [0, 3, 6, 9])
        with pytest.raises(KeyError):
            idx2['idx3_loc']
        with pytest.raises(KeyError):
            idx['idx3_loc']
        with pytest.raises(KeyError):
            idx['idx2_loc']
        # shadow global keys by local keys
        idx3.local['idx2'] = 1
        assert allc(np.nonzero(idx['idx2'])[0], [0, 2, 4, 6, 8])
        assert allc(np.nonzero(idx3['idx2'])[0], [1])
        # slicing
        assert allc(np.nonzero(idx3[:])[0], [0, 1, 2])
        # deletition
        del idx3['idx2']
        with pytest.raises(KeyError):
            idx['idx2']
        with pytest.raises(KeyError):
            idx2['idx2']
        with pytest.raises(KeyError):
            idx3['idx2']
        for key in idx3.keys():
            if '_loc' in key:
                del idx2[key]
        assert set(idx.keys()) == set(['idx3'])
        assert set(idx2.keys()) == set(['idx3'])
        assert set(idx3.keys()) == set(['idx3', 'idx3_loc'])

    def test_subindex(self):
        idx, idx2, idx3 = self.create_idx()
        subidx = idx.subindex('idx2')
        del idx2['idx2_loc']
        assert len(idx2) == len(subidx)
        for key in idx2.keys():
            assert (idx2[key] == subidx[key]).all()

    def test_on(self):
        idx, idx2, idx3 = self.create_idx()
        allc = np.allclose
        assert allc(idx3.on(idx, 'idx3_loc', nums=True), [4, 8])
        assert allc(idx3.on(idx, [1, 2], nums=True), [4, 8])
        assert allc(idx3.on(idx, [False, True, True], nums=True),[4, 8])
        assert allc(idx3.on(idx, nums=True), [0, 4, 8])
        assert allc(idx.on(idx3, 'idx_loc', nums=True), [0])
        assert allc(idx.on(idx3, 'idx_loc'), [True, False, False])

    def test_name_validation(self):
        idx, idx2, idx3 = self.create_idx()
        with pytest.raises(KeyError):
            idx['12aaa'] = [2, 4]
        with pytest.raises(KeyError):
            idx[123] = [2, 4]
        with pytest.raises(KeyError):
            idx['a*b'] = [2, 4]


class TestDomainIndex(Simple2D):
    class DummyDomain(object):
        def __init__(self, coors, conec, etype):
            # coors is coors array or nindex or parent domain
            # conec is conec array or lst
            self.etype = etype
            self.btype = self.__class__
            self.index = index.DomainIndex(coors, conec, self)
            #
            self.conec = self.index.conec
            self.faces = self.index.create_faces()
            # self.faces.faces = self.faces.index.create_faces()
            self.superdomain = None

        def subdomain(self, kov=None):
            lst = self.index.egroup(kov)
            return self.__class__(self.index, lst, self.etype)

    def create_index(self):
        d = self.DummyDomain(self.coors, self.conec2D, self.etype2D)
        # d.index.nidx.root.glob.update(self.ngroups)
        # d.index.eidx.root.glob.update(self.egroups2D)
        d.index.nidx.update_g(self.ngroups)
        d.index.update_g(self.egroups2D)
        d.faces.index.map_by_conec_g(self.egroups1D, self.conec1D)
        d.faces.faces.index.map_by_conec_g(self.egroups0D,
                                           self.conec0D)
        return d

    def agreed_conec(self, key, dom, con, unique=False, glob=True):
        from fempy.domain import tools
        if glob:
            a = dom.subdomain(key).index.conec_g
        else:
            a = dom.subdomain(key).index.conec
        # a = dom.index.subindex(key, None).conec_g
        b = con
        if unique:
            a = a[tools.unique_rows(a, strict=False)]
        tools.agree_rows(a, b)  # raises value error if not agreed

    def test_simple_domain2D_index(self):
        d = self.domain2D
        # d = self.create_index()

        # DOMAIN DATA
        assert np.allclose(d.index.coors, self.coors[:-1])
        assert np.allclose(d.index.conec_g, self.conec2D)
        assert np.allclose(d.index.conec_r, self.conec2D)
        assert np.allclose(d.index.conec, self.conec2D)

        # DOMAIN NGROUPS
        # ngroup from nidx
        assert np.allclose(d.index.ngroup('cline'), [3, 4, 5])
        # ngroup from eidx
        assert np.allclose(d.index.ngroup('q3'), [3, 4, 6, 7])
        # ngroup from faces
        assert np.allclose(d.index.ngroup('t'), [6, 7, 8])
        # ngroup from faces faces
        assert np.allclose(d.index.ngroup('c2'), [2])
        # test boundary
        assert np.allclose(d.index.ngroup('BOUNDARY'),
                           [0, 1, 2, 3, 5, 6, 7, 8])
        assert np.allclose(d.index.ngroup('boundary'),
                           [0, 1, 2, 3, 5, 6, 7, 8])
        # DOMAIN FACES NGROUPS
        assert np.allclose(d.faces.index.ngroup('cline'), [3, 4, 5])
        assert np.allclose(d.faces.index.ngroup('q3'), [3, 4, 6, 7])
        assert np.allclose(d.faces.index.ngroup('t'), [6, 7, 8])
        assert np.allclose(d.faces.index.ngroup('c2'), [2])
        assert np.allclose(d.faces.index.ngroup('BOUNDARY'),
                           [0, 1, 2, 3, 5, 6, 7, 8])
        assert np.allclose(d.faces.index.ngroup('boundary'),
                           [0, 1, 2, 3, 5, 6, 7, 8])
        # DOMAIN FACES FACES NGROUPS
        assert np.allclose(d.faces.faces.index.ngroup('cline'), [3, 4, 5])
        assert np.allclose(d.faces.faces.index.ngroup('q3'), [3, 4, 6, 7])
        assert np.allclose(d.faces.faces.index.ngroup('t'), [6, 7, 8])
        assert np.allclose(d.faces.faces.index.ngroup('c2'), [2])
#        assert np.allclose(d.faces.faces.index.ngroup('BOUNDARY'),
#                           [0, 1, 2, 3, 5, 6, 7, 8])
        assert np.allclose(len(d.faces.faces.index.ngroup('BOUNDARY')), 0)
        assert np.allclose(len(d.faces.faces.index.ngroup('boundary')), 0)

        # DOMAIN EGROUPS
        # from eidx
        assert np.allclose(d.index.egroup('q3'), [4, 5])
        assert np.allclose(d.index.egroup('q3+q4'), [4, 5, 6, 7])
        # from faces
        d.faces.index['q3f'] = d.faces.index.egroup('q3')
        assert np.allclose(d.index.egroup('q3f'), [4, 5])
        d.faces.faces.index['q3ff'] = \
            d.faces.faces.index.egroup('q3')
        assert np.allclose(d.index.egroup('q3ff'), [4, 5])
        # from nodes
        d.ngroups.setitem_g('q2n', [1, 2, 4, 5, 9])
        assert np.allclose(d.index.egroup('q2n'), [2, 3])

        # DOMAIN FACES EGROUPS
        # assert np.allclose(d.faces.index.egroup('t'), [4, 5])
        self.agreed_conec('t', d.faces, self.conec1D[[4, 5]])
        self.agreed_conec('t+l', d.faces, self.conec1D[[4, 5, 6, 7]])
        self.agreed_conec('boundary', d.faces, self.conec1D[:-1])
        self.agreed_conec('q3', d.faces, np.asarray([[3, 4], [4, 3],
                                                     [4, 6], [6, 4],
                                                     [4, 7], [7, 4],
                                                     [6, 3], [7, 6]]))  # ???
        # What if we unsort
        v = d.faces.index.search_elems_in_superdomain('q3', sort=False)
        self.agreed_conec(v, d.faces, np.asarray([[3, 4],
                                                  [4, 6], [6, 4],
                                                  [4, 7],
                                                  [6, 3], [7, 6]]))  # ???
        d.ngroups.setitem_g('q3n', [3, 4, 6, 7])
        self.agreed_conec('q3n', d.faces, np.asarray([[3, 4], [4, 3],
                                                      [4, 6], [6, 4],
                                                      [4, 7], [7, 4],
                                                      [6, 3], [7, 6]]))  # ???
        # DOMAIN FACES FACES EGROUPS
        # assert np.allclose(d.faces.index.egroup('t'), [4, 5])
        self.agreed_conec('t', d.faces.faces, np.asarray([[6], [7], [8]]),
                          unique=True)
        self.agreed_conec('t+l', d.faces.faces,
                          np.asarray([[0], [3], [6], [7], [8]]),
                          unique=True)
        assert len(d.faces.faces.index.egroup('boundary')) == 0
        self.agreed_conec('q3', d.faces.faces,
                          np.asarray([[3], [4], [6], [7]]),
                          unique=True)
        self.agreed_conec('q3n', d.faces.faces,
                          np.asarray([[3], [4], [6], [7]]),
                          unique=True)

        ############  SUBDOMAIN
        d = self.domain2D
        # d = self.create_index()
        s = d.subdomain('q4')
        assert np.allclose(s.index.coors, self.coors[[4, 5, 7, 8]])
        assert np.allclose(s.index.conec_g, [[4, 5, 7], [5, 8, 7]])
        assert np.allclose(s.index.conec_r, [[4, 5, 7], [5, 8, 7]])
        assert np.allclose(s.index.conec, [[0, 1, 2], [1, 3, 2]])

        # DOMAIN NGROUPS
        # ngroup from nidx
        assert np.allclose(s.index.ngroup('cline'), [0, 1])
        # ngroup from eidx
        assert np.allclose(s.index.ngroup('q3'), [0, 2])
        s.index.local['q3'] = [1]
        assert np.allclose(s.index.egroup('q3'), [1])
        assert np.allclose(s.index.ngroup('q3'), [1, 2, 3])
        s.index.nidx.local['q3'] = [2, 3]
        assert np.allclose(s.index.ngroup('q3'), [2, 3])
        s = d.subdomain([5, 6])
        assert np.allclose(s.index.egroup('q3'), [0])
        assert np.allclose(s.index.egroup('q4'), [1])
        # ngroup from faces
        # d = self.create_index()
        d = self.domain2D
        s = d.subdomain('q4')
        assert np.allclose(s.index.ngroup('t'), [2, 3])
        # ngroup from faces faces
        assert np.allclose(s.index.ngroup('c4'), [3])
        # test boundary
        assert np.allclose(s.index.ngroup('BOUNDARY'), [1, 2, 3])
        assert np.allclose(s.index.ngroup('boundary'), [0, 1, 2, 3])
        # DOMAIN FACES NGROUPS
        assert np.allclose(s.faces.index.ngroup('cline'), [0, 1])
        assert np.allclose(s.faces.index.ngroup('q3'), [0, 2])
        assert np.allclose(s.faces.index.ngroup('t'), [2, 3])
        assert np.allclose(s.faces.index.ngroup('c4'), [3])
        assert np.allclose(s.faces.index.ngroup('BOUNDARY'), [1, 2, 3])
        assert np.allclose(s.faces.index.ngroup('boundary'), [0, 1, 2, 3])
        # DOMAIN FACES FACES NGROUPS
        assert np.allclose(s.faces.faces.index.ngroup('cline'), [0, 1])
        assert np.allclose(s.faces.faces.index.ngroup('q3'), [0, 2])
        assert np.allclose(s.faces.faces.index.ngroup('t'), [2, 3])
        assert np.allclose(s.faces.faces.index.ngroup('c4'), [3])
        assert np.allclose(len(s.faces.faces.index.ngroup('BOUNDARY')), 0)
        assert np.allclose(len(s.faces.faces.index.ngroup('boundary')), 0)

        # DOMAIN EGROUPS
        s = d.subdomain('q3+q4')
        # from eidx
        assert np.allclose(s.index.egroup('q3'), [0, 1])
        assert np.allclose(s.index.egroup('q3+q4'), [0, 1, 2, 3])
        # from faces
        s.faces.index['q3f'] = s.faces.index.egroup('q3')
        assert np.allclose(s.index.egroup('q3f'), [0, 1])
        s.faces.faces.index['q3ff'] = \
            s.faces.faces.index.egroup('q3')
        assert np.allclose(s.index.egroup('q3ff'), [0, 1])
        # from nodes
        s.index.nidx['q4n'] = [1, 2, 4, 5]
        assert np.allclose(s.index.egroup('q4n'), [2, 3])

        # DOMAIN FACES EGROUPS
        # assert np.allclose(d.faces.index.egroup('t'), [4, 5])
        self.agreed_conec('t', s.faces, self.conec1D[[4, 5]])
        self.agreed_conec('t', s.faces, np.asarray([[1, 0], [2, 1]]),
                          glob=False)
        self.agreed_conec('t+l', s.faces, self.conec1D[[4, 5, 6]])
        self.agreed_conec('boundary', s.faces, np.asarray([[3, 4], [4, 5],
                                                           [5, 8], [8, 7],
                                                           [7, 6], [6, 3]]))
        self.agreed_conec('BOUNDARY', s.faces, np.asarray([[5, 8], [8, 7],
                                                           [7, 6], [6, 3]]))
        self.agreed_conec('cut', s.faces, np.asarray([[3, 4], [4, 5]]))
        self.agreed_conec('CUT', s.faces, np.asarray([[3, 4], [4, 5]]))
        self.agreed_conec('q3', s.faces, np.asarray([[3, 4],
                                                     [4, 6], [6, 4],
                                                     [4, 7], [7, 4],
                                                     [6, 3], [7, 6]]))  # ???
        # What if we unsort
        v = s.faces.index.search_elems_in_superdomain('q3', sort=False)
        self.agreed_conec(v, s.faces, np.asarray([[3, 4],
                                                  [4, 6], [6, 4],
                                                  [4, 7],
                                                  [6, 3], [7, 6]]))  # ???
        s.index.nidx['q3n'] = [0, 1, 3, 4]
        self.agreed_conec('q3n', d.faces, np.asarray([[3, 4], [4, 3],
                                                      [4, 6], [6, 4],
                                                      [4, 7], [7, 4],
                                                      [6, 3], [7, 6]]))  # ???        
#        # DOMAIN FACES FACES EGROUPS
#        # assert np.allclose(d.faces.index.egroup('t'), [4, 5])
        self.agreed_conec('t', s.faces.faces, np.asarray([[6], [7], [8]]),
                          unique=True)
        self.agreed_conec('t+l', s.faces.faces,
                          np.asarray([[3], [6], [7], [8]]),
                          unique=True)
        assert len(s.faces.faces.index.egroup('boundary')) == 0
        self.agreed_conec('q3', d.faces.faces,
                          np.asarray([[3], [4], [6], [7]]),
                          unique=True)
        self.agreed_conec('q3n', d.faces.faces,
                          np.asarray([[3], [4], [6], [7]]),
                          unique=True)

    def test_subdomain_indexing_ngroups2D(self):
        d = self.domain2D
        q4 = d['q4']
        assert np.allclose(d.coors[q4], d.coors['q4'])
        assert np.allclose(d.coors[q4.index], d.coors['q4'])
        assert np.allclose(q4.coors[d], q4.coors)
        assert np.allclose(q4.coors[d.index], q4.coors)
        qb = d['q1+q2']
        d.ngroups['qb'] = qb
        assert np.allclose(d.coors['qb'], qb.coors)
        qb = d['q1+q2']
        d.ngroups['qb'] = qb.index
        assert np.allclose(d.coors['qb'], qb.coors)

    def test_subdomain_indexing_egroups2D(self):
        d = self.domain2D
        q4 = d['q4']
        assert np.allclose(d.gvol[q4], d.gvol['q4'])
        assert np.allclose(d.gvol[q4.index], d.gvol['q4'])
        assert np.allclose(q4.gvol[d], q4.gvol)
        assert np.allclose(q4.gvol[d.index], q4.gvol)
        qb = d['q1+q2']
        d.egroups['qb'] = qb
        assert np.allclose(d.gvol['qb'], qb.gvol)
        d.egroups['qb'] = qb.index
        assert np.allclose(d.gvol['qb'], qb.gvol)

    def test_subdomain_indexing_egroups1D(self):
        d = self.domain1D
        bo = d['b+o']
        assert np.allclose(d.gvol[bo], d.gvol['b+o'])
        assert np.allclose(d.gvol[bo.index], d.gvol['b+o'])
        assert np.allclose(bo.gvol[d], bo.gvol)
        assert np.allclose(bo.gvol[d.index], bo.gvol)

    def test_subdomains_1D(self):
        d = self.domain1D['b+o']
        assert d.nelem == 3
        assert d.nnode == 4
        assert d.faces.nelem == 6
        assert d.faces.nnode == 4
        assert d.boundary.nelem == 2
        assert d.boundary.nnode == 2
        assert self.domain1D.boundary['__OUTER__'].nelem == 1
        assert d.boundary['__outer__'].nelem == 2


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
