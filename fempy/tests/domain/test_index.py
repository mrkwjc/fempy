# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""

import numpy as np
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
        assert idx.n == idx.N
        idx2 = index.HierarchicalIndex(10, [1, 2, 4])
        assert idx2.parent.n == idx2.parent.N
        idx3 = index.HierarchicalIndex(idx2, [1, 2])
        assert idx3.parent.parent.n == idx3.parent.parent.N
        assert len(idx3.hierarchy) == 3
        assert idx3.hierarchy[0] == idx
        assert idx3.hierarchy[-1] == idx2

    def test_index_masks(self):
        idx, idx2, idx3 = self.create_idx()
        assert np.all(np.nonzero(idx['idx2'])[0] == [0, 2, 4, 6, 8])
        assert np.all(np.nonzero(idx['idx3'])[0] == [0, 4, 8])
        assert np.all(np.nonzero(idx2['idx3'])[0] == [0, 2, 4])
        assert np.all(idx3['idx_loc'] == [True, False, False])  # 0 ist True
        assert np.all(idx3['idx2_loc'] == [False, True, True])
        assert np.all(np.nonzero(idx['idx_loc'])[0] == [0, 3, 6, 9])
        with pytest.raises(KeyError):
            idx2['idx3_loc']
        with pytest.raises(KeyError):
            idx['idx3_loc']
        with pytest.raises(KeyError):
            idx['idx2_loc']
        # shadow global keys by local keys
        idx3.local['idx2'] = 1
        assert np.all(np.nonzero(idx['idx2'])[0] == [0, 2, 4, 6, 8])
        assert np.all(np.nonzero(idx3['idx2'])[0] == [1])
        # slicing
        assert np.all(np.nonzero(idx3[:])[0] == [0, 1, 2])
        # deletition
        del idx3['idx2']
        with pytest.raises(KeyError):
            idx['idx2']
        with pytest.raises(KeyError):
            idx2['idx2']
        with pytest.raises(KeyError):
            idx2['idx2']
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


class TestNIndex(Simple2D):
    def test_nidx(self):
        nidx = index.NIndex(self.coors, self.conec2D)
        nidx.superroot.update(self.ngroups)
        assert np.allclose(nidx.coors, self.coors[:-1])
        assert np.allclose(nidx.superroot.coors, self.coors)
        subnidx = nidx.subindex('cline')
        assert np.allclose(subnidx.parent.coors, self.coors[:-1])
        assert np.allclose(subnidx.superroot.coors, self.coors)
        assert np.allclose(subnidx.coors, self.coors[[3, 4, 5]])
        subnidx['empty'] = []
        assert np.allclose(subnidx['empty'], False)
        subnidx['full'] = subnidx[:]
        assert np.allclose(subnidx['full'], True)
        assert np.allclose(np.nonzero(subnidx.root['full'])[0], [3, 4, 5])
        subnidx2 = subnidx.subindex([0, 1])
        assert np.allclose(np.nonzero(subnidx2.onroot())[0], [3, 4])
        assert np.allclose(subnidx2.coors, self.coors[[3, 4]])


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
