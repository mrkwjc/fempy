# -*- coding: utf-8 -*-

import numpy as np


class Domain(object):
    def __init__(self, coors, conec, etypes, boundary=None,
                 egroups={}, ngroups={}, tol=1e-7):
        self.__tol = tol
        self.egroups = egroups
        self.ngroups = ngroups
        self.__original_coors = np.asarray(coors)
        self.__coors = self.__analyze_coors()
        self.__conec = conec
        self.__etypes = etypes
        self.__einstances = self.__analyze_etypes()
        if boundary is not None:
            assert (self.coors() == boundary.coors()).all()
        self.boundary = boundary
        self.tol = tol

    @property
    def ndime(self):
        return self.__coors.shape[1]
    
    @property
    def nnode(self):
        return self.__coors.shape[0]

    @property
    def nelem(self):
        return len(self.__conec)

#    @property
#    def etypes(self):
#        return self.__etypes

    def coors(self, group=None):
        if group is None:
            return self.__coors
        else:
            return self.__coors[self.ngroups[group]]

    def elems(self, group=None):  # returns iterator
        if group is None:
            keys = self.__conec.keys()
        else:
            keys = self.egroups[group]
        for k in keys:
            etype = self.__etypes[k]
            einstance = self.__einstances[etype]
            con = self.__conec[k]
            x = self.__coors[con]
            einstance.init(x, kcon=con)  # mcon is to be used in K assembling
            yield einstance

    def __analyze_coors(self):
        # Analyze coors to get dimension
        coors = self.__original_coors  # nodes supposed to be 3D always?
        tol = self.__tol
        unique0 = (abs(coors[:, 0] - coors[0, 0]) < tol).all()
        unique1 = (abs(coors[:, 1] - coors[0, 1]) < tol).all()
        unique2 = (abs(coors[:, 2] - coors[0, 2]) < tol).all()
        if not unique0 and not unique1 and not unique2:
            coors = coors
        elif unique0 and not unique1 and not unique2:
            coors = coors[:, [1, 2]]
        elif not unique0 and unique1 and not unique2:
            coors = coors[:, [0, 2]]
        elif not unique0 and not unique1 and unique2:
            coors = coors[:, [0, 1]]
        elif unique0 and unique1 and not unique2:
            coors = coors[:, [2]]
        elif unique0 and not unique1 and unique2:
            coors = coors[:, [1]]
        elif not unique0 and unique1 and unique2:
            coors = coors[:, [0]]
        else:
            raise ValueError("Single point in nodes")
        return coors

    def __analyze_etypes(self):
        etypes_groups = {}
        for k in self.__conec.keys():
            etype = self.__etypes[k]
            try:
                etypes_groups[etype] += [k]
            except:
                etypes_groups[etype] = [k]
        # Create element instances
        # TODO - should depend on self.ndime!
        einstances = {}
        for etype, elems in etypes_groups.iteritems():
            # BTW: Add groups for egroups
            # self.egroups['element_' + str(etype)] = elems  # do we need this?
            # Create element instance
            if etype in ['point', 'Point1n', 15]:
                # from fempy.elems import Point1n
                # einst = Point1n()
                einst = None  # Do we need such dummy elements?
            elif etype in ['lin2', 'line2', 'Line2n1g', 1]:
                from fempy.elems import Line2n1g
                einst = Line2n1g()
            elif etype in ['lin3', 'line3', 'Line3n2g', 8]:
                from fempy.elems import Line3n2g
                einst = Line3n2g()
            elif etype in ['tri3', 'tria3', 'Tria3n1g', 2]:
                from fempy.elems import Tria3n1g
                einst = Tria3n1g()
            elif etype in ['tri6', 'tria6', 'Tria6n3g', 9]:
                from fempy.elems import Tria6n3g
                einst = Tria6n3g()
            elif etype in ['tet4', 'tetr4', 'Tetr4n1g', 4]:
                from fempy.elems import Tetr4n1g
                einst = Tetr4n1g()
            elif etype in ['tet10', 'tetr10', 'Tetr10n4g', 11]:
                from fempy.elems import Tetr10n4g
                einst = Tetr10n4g()
            else:
                raise TypeError('Not supported element "%s" in %iD space'
                                % (etype, self.ndime))
            #if einst is not None:
            einstances[etype] = einst
        return einstances


#### MESH
#class ArrayWithGroups(np.ndarray):  # Array with groups
#    def __new__(cls, coors, groups={}):
#        obj = np.asarray(coors).view(cls)
#        obj.groups = groups
#        return obj
#
#    def __array_finalize__(self, obj):
#        if obj is None:
#            return
#        self.groups = getattr(obj, 'groups', None)
#
#    def __getitem__(self, key):
#        if key in self.groups.keys():
#            key = self.groups[key]
#        return np.ndarray.__getitem__(self, key).view(np.ndarray)



import pytest


class TestDomain(object):
    def circle2D(self, r=1.0, center=(0, 0), **kwargs):
        from fempy.geometry import Point, CircularArc, PlaneSurface
        xc, yc = center
        O = Point(center)
        A = Point((xc+r, yc), groups=['A'])
        B = Point((xc, yc+r), groups=['B'])
        C = Point((xc-r, yc), groups=['C'])
        D = Point((xc, yc-r), groups=['D'])
        AOB = CircularArc(A, O, B, groups=['AB', 'boundary'])
        BOC = CircularArc(B, O, C, groups=['BC', 'boundary'])
        COD = CircularArc(C, O, D, groups=['CD', 'boundary'])
        DOA = CircularArc(D, O, A, groups=['DA', 'boundary'])

        AOA = PlaneSurface([AOB, BOC, COD, DOA], groups=['domain'])
        return AOA

    def test_domian_from_gmsh(self):
        AOA = self.circle2D()
        

if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file
