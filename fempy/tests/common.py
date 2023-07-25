# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""
from fempy.backends import np
from fempy.domain.domain import Domain
from fempy.domain import elems
from fempy.tests import testdata


class Simple2D(object):
    """
      6 __7__ 8
       |\ |\ |
      3|_\4_\|5
       |\ |\ |
       |_\|_\|__
      0   1  2  9

    """
    coors = np.array([[0, 0],   # 0
                      [1, 0],   # 1
                      [2, 0],   # 2
                      [0, 1],   # 3
                      [1, 1],   # 4
                      [2, 1],   # 5
                      [0, 2],   # 6
                      [1, 2],   # 7
                      [2, 2],   # 8
                      [3, 0]],  # 9
                     dtype=float)
    conec2D = np.array([[0, 1, 3],   # 0
                        [1, 4, 3],   # 1
                        [1, 2, 4],   # 2
                        [2, 5, 4],   # 3
                        [3, 4, 6],   # 4
                        [4, 7, 6],   # 5
                        [4, 5, 7],   # 6
                        [5, 8, 7]],  # 7
                       dtype=int)
    conec1D = np.array([[0, 1],   # 0
                        [1, 2],   # 1
                        [2, 5],   # 2
                        [5, 8],   # 3
                        [8, 7],   # 4
                        [7, 6],   # 5
                        [6, 3],   # 6
                        [3, 0],   # 7
                        [2, 9]],  # 8
                       dtype=int)
    conec0D = np.array([[0],   # 0
                        [2],   # 1
                        [6],   # 2
                        [8],   # 3
                        [9]],  # 4
                       dtype=int)
    etype2D = elems.Tria31
    etype1D = elems.Line21
    etype0D = elems.Point10
    egroups2D = {'q1': [0, 1], 'q2': [2, 3], 'q3': [4, 5], 'q4': [6, 7]}
    egroups1D = {'b': [0, 1], 'r': [2, 3], 't': [4, 5], 'l': [6, 7], 'o': [8]}
    egroups0D = {'c1': [0], 'c2': [1], 'c3': [2], 'c4': [3], 'c5': [4]}
    ngroups = {'cline': [[3, 4], [4, 5]], 'cpoint': [4], 'opoint': [9],
               'cross': [6, 4, 2]}
    cegroups1D = {}
    for k, v in egroups1D.items():
        cegroups1D[k] = conec1D[v]
    cegroups0D = {}
    for k, v in egroups0D.items():
        cegroups0D[k] = conec0D[v]

    @property
    def domain2D(self):
        d = Domain(self.coors.copy(), self.conec2D, egroups=self.egroups2D,
                   ngroups=self.ngroups)
        d.faces.egroups.update_by_conec_g(self.cegroups1D)
        d.faces.faces.egroups.update_by_conec_g(self.cegroups0D)
#        ff = d.faces.faces
#        for k, v in self.egroups1D.items():
#            f.eidx.root.set_value_by_conec(k, self.conec1D[v])
#            # f.egroups.set_group_by_conec(k, self.conec1D[v], glob=True)
#            # d.ngroups.update_global([(k, self.conec1D[v])])
#        for k, v in self.egroups0D.items():
#            ff.eidx.root.set_value_by_conec(k, self.conec1D[v])
#            ff.egroups.set_group_by_conec(k, self.conec0D[v], glob=True)
            # d.ngroups.update_global([(k, self.conec0D[v])])
        return d

    @property
    def domain1D(self):
        d = Domain(self.coors.copy(), self.conec1D, egroups=self.egroups1D,
                   ngroups=self.ngroups)
        d.faces.egroups.update_by_conec_g(self.cegroups0D)
#        f = d.faces
#        for k, v in self.egroups0D.items():
#            f.egroups.set_group_by_conec(k, self.conec0D[v], glob=True)
#            # d.ngroups.update_global([(k, self.conec0D[v])])
        return d

    @property
    def domain0D(self):
        return Domain(self.coors.copy(), self.conec0D, egroups=self.egroups0D,
                      ngroups=self.ngroups)

    def domain2Dmv(self, v=[0, 0]):
        v = np.asarray(v)
        self.coors[4] += v  # move center point
        d = self.domain2D
        self.coors[4] -= v  # restore center point
        return d


class Simple3D(object):
    """
    Simple 3D domain
    """
    coors = np.loadtxt(testdata + 'simple3D.coors', dtype=float)

    conec3D = np.loadtxt(testdata + 'simple3D.conec3D', dtype=int)
    conec2D = np.loadtxt(testdata + 'simple3D.conec2D', dtype=int)
    conec1D = np.loadtxt(testdata + 'simple3D.conec1D', dtype=int)
    conec0D = np.loadtxt(testdata + 'simple3D.conec0D', dtype=int, ndmin=2)

    etype3D = elems.Tetr41
    etype2D = elems.Tria31
    etype1D = elems.Line21
    etype0D = elems.Point10

    egroups3D = {'center':  [0, 1, 2, 3],      # center elements
                 'bottome': [5, 10, 12, 6],    # elems with bottom faces
                 'lefte':   [5, 11, 9, 13],    # elems with left faces
                 'fronte':  [10, 13, 14, 15],  # elems with front faces
                 'righte':  [15, 12, 7, 8],    # elems with right faces
                 'backe':   [8, 6, 11, 4],     # elems with back faces
                 'tope':    [4, 9, 14, 7]}     # elems with top faces
    egroups2D = {'bottom':  [0, 1, 2, 3],      # z = 0
                 'left':    [4, 5, 6, 7],      # y = 0
                 'front':   [8, 9, 10, 11],    # x = 1
                 'right':   [12, 13, 14, 15],  # y = 1
                 'back':    [16, 17, 18, 19],  # x = 0
                 'top':     [20, 21, 22, 23]}  # z = 1
    egroups1D = {'bottoml': [0, 1, 2, 3],
                 'topl':    [4, 5, 6, 7],
                 'leftl':   [0, 4, 8, 9],
                 'frontl':  [1, 5, 9, 10],
                 'rightl':  [2, 6, 10, 11],
                 'backl':   [3, 7, 11, 8]}
    egroups0D = {'bottomc': [0, 1, 2, 3],
                 'topc':    [4, 5, 6, 7],
                 'leftc':   [0, 1, 4, 5],
                 'frontc':  [1, 2, 5, 6],
                 'rightc':  [2, 3, 6, 7],
                 'backc':   [3, 0, 7, 4]}
    ngroups = {'corners': [0, 1, 2, 3, 4, 5, 6, 7],
               'centers': [8, 9, 10, 11, 12, 13]}

    cegroups2D = {}
    for k, v in egroups2D.items():
        cegroups2D[k] = conec2D[v]
    cegroups1D = {}
    for k, v in egroups1D.items():
        cegroups1D[k] = conec1D[v]
    cegroups0D = {}
    for k, v in egroups0D.items():
        cegroups0D[k] = conec0D[v]

    @property
    def domain3D(self):
        d = Domain(self.coors.copy(), self.conec3D, egroups=self.egroups3D,
                   ngroups=self.ngroups)
        d.faces.egroups.update_by_conec_g(self.cegroups2D)
        d.faces.faces.egroups.update_by_conec_g(self.cegroups1D)
        d.faces.faces.faces.egroups.update_by_conec_g(self.cegroups0D)
        return d
#
#        f = d.faces
#        ff = f.faces
#        fff = ff.faces
#        for k, v in self.egroups2D.items():
#            f.egroups.set_group_by_conec(k, self.conec2D[v], glob=True)
#        for k, v in self.egroups1D.items():
#            ff.egroups.set_group_by_conec(k, self.conec1D[v], glob=True)
#        for k, v in self.egroups0D.items():
#            fff.egroups.set_group_by_conec(k, self.conec0D[v], glob=True)
#        return d

    @property
    def domain2D(self):
        return Domain(self.coors, self.conec2D, egroups=self.egroups2D,
                      ngroups=self.ngroups)

    @property
    def domain1D(self):
        return Domain(self.coors, self.conec1D, egroups=self.egroups1D,
                      ngroups=self.ngroups)

    @property
    def domain0D(self):
        return Domain(self.coors, self.conec0D, egroups=self.egroups0D,
                      ngroups=self.ngroups)


def SquareWithCircle(hole=False, order=1, rotate=False, quads=False):
    """
    Produces square domain (a=1) with circular inclusion (r=0.25) for testing.
    """
    from fempy.geometry import Rectangle, Circle, Gmsh
    R = Rectangle(lb=(-0.5, -0.5))
    R.add_to_groups('r')
    C = Circle(r=0.25, center=(0, 0.))
    C.add_to_groups('c')
    R.add_hole(C)
    if not hole:
        R = R + C  # now we have C in 'c, domain', R in 'r, domain'
    if rotate:
        R.rotate(np.pi/3., axis=[1., 1, 1])
    gm = Gmsh(R)
    if quads:
        gm.add_custom_line('Mesh.Algorithm = 11;')
    return gm.domain(order=order)


def _random_string(length):
    import random
    import string
    return ''.join(random.choice(string.ascii_letters)
                   for m in range(length))


def BoxWithBall(hole=False, order=1, elsize=0.5):
    """
    Produces box domain (a=1) with spherical inclusion (r=0.25) for testing.
    """
    import gmsh
    from fempy.geometry import Gmsh
    gmsh.initialize()
    fname = 'test_box_with_ball'  # _' + _random_string(4)
    gmsh.model.add(fname)
    box = gmsh.model.occ.addBox(-0.5, -0.5, -0.5, 1, 1, 1)
    sphere = gmsh.model.occ.addSphere(0, 0, 0, 0.25)

    if not hole:
        gmsh.model.occ.fragment([(3, box)], [(3, sphere)])
    else:
        gmsh.model.occ.cut([(3, box)], [(3, sphere)])

    entities3D = {3: 'box', 2: 'ball'}
    entities2D = {8: 'left', 13: 'right',   # x-axis
                  9: 'bottom', 11: 'top',   # y-axis
                  10: 'front', 12: 'back',  # z-axis
                  7: 'sphere'}
    entities0D = {12: 'origin', 17: 'abc'}

    if hole:
        # gmsh.model.removeEntities([(3, sphere)], recursive=True)
        entities3D.pop(2)

    entities = {3: entities3D, 2: entities2D, 0: entities0D}
    gmsh.option.setNumber('Mesh.ElementOrder', order)
    gmsh.option.setNumber('Mesh.MeshSizeMax', elsize)
    gmsh.option.setNumber('Mesh.HighOrderOptimize', 1)
    # gmsh.model.mesh.optimize('HighOrder')

    g = Gmsh(fname, entities=entities)
    d = g.domain()
    gmsh.model.remove()
    gmsh.finalize()
    return d


def Box(N=7, elsize=1., order=1, name=None, verbose=False, hexa=False):
    """
    Produces haxahedralized box.
    """
    import gmsh
    from fempy.geometry import Gmsh
    gmsh.initialize()
    name = f'vox{N}' if name is None else name
    gmsh.model.add(name)
    gmsh.option.setNumber('Mesh.MshFileVersion', 2)
    gmsh.option.setNumber('Mesh.Algorithm3D', 10)
    gmsh.option.setNumber("General.Terminal", verbose)

    gmsh.model.occ.addBox(0, 0, 0, N, N, N, tag=1)
    gmsh.model.occ.synchronize()

    incomplete = np.allclose(order, 1.5)
    gmsh.option.setNumber('Mesh.MeshSizeMax', elsize)
    gmsh.option.setNumber('Mesh.ElementOrder', order if not incomplete else 2)
    if hexa:
        gmsh.model.mesh.setTransfiniteAutomatic()
        if incomplete:
            gmsh.option.setNumber('Mesh.SecondOrderIncomplete', 1)
    d = Gmsh(name).domain()
    gmsh.model.remove()
    gmsh.finalize()
    return d


def Square(N=7, elsize=1., order=1, name=None, verbose=False, quads=False):
    """
    Produces haxahedralized box.
    """
    import gmsh
    from fempy.geometry import Gmsh
    gmsh.initialize()
    name = f'vox{N}' if name is None else name
    gmsh.model.add(name)
    gmsh.option.setNumber('Mesh.MshFileVersion', 2)
    gmsh.option.setNumber("General.Terminal", verbose)

    gmsh.model.occ.addRectangle(0, 0, 0, N, N, tag=1)
    gmsh.model.occ.synchronize()

    incomplete = np.allclose(order, 1.5)
    gmsh.option.setNumber('Mesh.MeshSizeMax', elsize)
    gmsh.option.setNumber('Mesh.ElementOrder', order if not incomplete else 2)
    if quads:
        gmsh.model.mesh.setTransfiniteAutomatic()
        if incomplete:
            gmsh.option.setNumber('Mesh.SecondOrderIncomplete', 1)
    d = Gmsh(name).domain()
    gmsh.model.remove()
    gmsh.finalize()
    return d


if __name__ == "__main__":
    simple2D = Simple2D()
    simple2D.domain0D
    simple2D.domain1D
    simple2D.domain2D

    simple3D = Simple3D()
    simple3D.domain0D
    simple3D.domain1D
    simple3D.domain2D
    simple3D.domain3D

    #SquareWithCircle()
    #BoxWithBall(hole=False, order=2)
    #Box(9, hexa=True)  # .preview()
    #Square(9, quads=True)  # .preview()
