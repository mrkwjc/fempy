# -*- coding: utf-8 -*-
"""
Created on Mon May 19 10:45:26 2014

@author: mwojc
"""
import numpy as np
from collection3 import Item, Collection


class Element(Item):
    pass


class Elements(Collection):
    attrs = ['conec'] + Collection.attrs

    def __init__(self, elems, **kwargs):
        if isinstance(elems, np.ndarray):  # this is conec
            self.conec = elems
            elems = [Element(i, con=con)  # create elems
                     for i, con in enumerate(elems)]
        Collection.__init__(self, elems, **kwargs)


class Node(Item):
    pass


class Nodes(Collection):
    attrs = ['coors'] + Collection.attrs

    def __init__(self, nodes, **kwargs):
        if isinstance(nodes, np.ndarray):  # array of coors
            self._coors = nodes
            nodes = [Node(i, x=x)  # create nodes
                     for i, x in enumerate(nodes)]
            Collection.__init__(self, nodes, **kwargs)


## Testing
import pytest


class TestElements(object):
    e1 = Element(number=0, groups=['a'], conec=[1, 2, 3], var=100)
    e2 = Element(number=1, groups=['a'], conec=[3, 2, 1], var=200)
    e3 = Element(number=2, groups=['a'], conec=[1, 2, 4], var=300)
    e4 = Element(number=3, groups=['b'], conec=[3, 4, 1], var=100)
    e5 = Element(number=4, groups=['b'], conec=[1, 3, 4], var=500)
    elems1 = Elements([e1, e2, e3, e4, e5])
    elems1.bbb = 'bbb'

    conec = np.array([[1, 2, 3], [3, 2, 1], [1, 2, 4], [3, 4, 1]])
    elems2 = Elements(conec, groups=['aaa'], etype='tria3')

    def test_search(self):
#        self.elems1.search('var', 100).search('group', 'a')[0] == self.e1
        self.elems2['aaa'].items == self.elems2.items


if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file
