# -*- coding: utf-8 -*-

import numpy as np
from fempy.geometry import tools


class Domain(object):
    def __init__(self, coors, conec, etypes, boundary=None,
                 egroups={}, ngroups={}, tol=1e-7):
        self.__tol = tol
        self.egroups = egroups
        self.ngroups = ngroups
        self.__original_coors = np.asarray(coors)
        self.__coors = self.__analyze_coors()
        self.__conec = conec
        self.__nodes = list(set(sum(self.ngroups.values(), [])))  # sorted?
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
    def ncoors(self):
        return self.__coors.shape[0]

    @property
    def nelem(self):
        return len(self.__conec)

    @property
    def vol(self):
        vol = 0.
        for e in self.elems():
            vol += e.gvol
        return vol

    def save(self, fname):
        tools.saveobj(self, fname, ext='.Domain')

    @classmethod
    def load(cls, fname):
        return tools.loadobj(fname, ext='.Domain')

    def coors(self, group=None):
        if group is None:
            return self.__coors
        else:
            return self.__coors[self.ngroups[group]]

    def conec(self, group=None):
        if group is None:
            return self.__conec
        else:
            return self.__conec[self.egroups[group]]
    
    def nodes(self, group=None):
        if group is None:
            return self.__nodes
        else:
            return self.ngroups[group]

    def elems(self, group=None):  # returns iterator
        if group is None:
            keys = self.__conec.keys()
        elif isinstance(group, str):
            keys = self.egroups[group]
        else:
            keys = group
        for k in keys:
            etype = self.__etypes[k]
            einstance = self.__einstances[etype]
            con = self.__conec[k]
            x = self.__coors[con]
            einstance.update(x, con=con)  # con is to be used in K assembling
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
            import fempy.elements as elems
            # BTW: Add groups for egroups
            # self.egroups['element_' + str(etype)] = elems  # do we need this?
            # Create element instance
            if self.ndime == 2:
                if etype in ['point', 'Point1', 15]:
                    einst = elems.Point1()
                elif etype in ['lin2', 'line2', 'Line21', 1]:
                    einst = elems.Face2DLine21()
                elif etype in ['lin3', 'line3', 'Line32', 8]:
                    einst = elems.Face2DLine32()
                elif etype in ['tri3', 'tria3', 'Tria31', 2]:
                    einst = elems.SolidTria31()
                elif etype in ['tri6', 'tria6', 'Tria63', 9]:
                    einst = elems.SolidTria63()
                else:
                    raise TypeError('Not supported element "%s" in %iD space'
                                    % (etype, self.ndime))
            elif self.ndime == 3:
                if etype in ['point', 'Point1', 15]:
                    einst = elems.Point1()
                elif etype in ['lin2', 'line2', 'Line21', 1]:
                    #einst = elems.Face3DLine21()
                    einst = None
                elif etype in ['lin3', 'line3', 'Line32', 8]:
                    # einst = elems.Face3DLine32()
                    einst = None
                elif etype in ['tri3', 'tria3', 'Tria31', 2]:
                    einst = elems.Face3DTria31()
                elif etype in ['tri6', 'tria6', 'Tria63', 9]:
                    einst = elems.Face3DTria63()
                elif etype in ['tet4', 'tetr4', 'Tetr41', 2]:
                    einst = elems.SolidTetr41()
                elif etype in ['tet10', 'tetr10', 'Tetr104', 9]:
                    einst = elems.SolidTetr104()
                else:
                    raise TypeError('Not supported element "%s" in %iD space'
                                    % (etype, self.ndime))
            #if einst is not None:
            einstances[etype] = einst
        return einstances


## Testing
import pytest


class TestDomain(object):
    from fempy.geometry import Circles
    C = Circles()

    def test_domain_from_gmsh(self):
        self.C.gmsh.domain(order=2)

if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file

#    from shapes import circles
#    AOA = circles()
#
#    domain = AOA.gmsh.domain(order=2)