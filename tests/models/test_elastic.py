# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:33 2016

@author: mwojc
"""

#
#if __name__ == "__main__":
#    from fempy.geometry.shapes import Rectangle
#    from fempy.solvers.linear import BICGSTABSolver, LGMRESSolver
#    from fempy.solvers.precon import DiagPreconditioner
#    from fempy.geometry import Point, Line, PlaneSurface
#    A = Point([0, 1], elsize=1, groups='A')
#    B = Point([0.2, 1], groups='B')
#    C = Point([1, 1], groups='C')
#    D = Point([1, 0], groups='D')
#    E = Point([0, 0], groups='E')
#    AB = Line(A, B, groups = 'load, top')
#    BC = Line(B, C, groups = 'top')
#    CD = Line(C, D, groups = 'right')
#    DE = Line(D, E, groups = 'bottom')
#    EA = Line(E, A, elsize=0.2, groups = 'left')
#    g = PlaneSurface([AB, BC, CD, DE, EA], elsize_factor=0.05, groups='domain')
#    d = g.gmsh.domain(2)
#    b = d.boundary
#    
#    #d = Rectangle(elsize_factor=0.2).gmsh.domain(1)
#    m = Axisymmetry(d)
#    #m = PlaneStrain(d)
#    m.lsolver = BICGSTABSolver()
#    #m.lsolver = DirectSolver()
#    #m.preconditioner = NonePreconditioner(m)
#    m.ev(20000, 0.3)
#
#    m.rho[:] = 2.
#    m.gravity[:] = [0., -9.81]
##    p = nScalar(d.boundary)
##    p['load'] = 10 * (d.ncoors['load', 0] - m.axis) * 2 *np.pi
##    m.p[:] = ongauss(p)
#    #m.q['top'] = [0, -10.] #* m.domain.boundary.radius['load'] * 2 * np.pi
#    #m.t['top, bottom'] = 10
#    #m.p['load'] = 10 #*0.1*2*np.pi
#    #m.p['right'] = 10
#    # m.f['A', 1] = -0.01
#
#    # m.u['top', 1] = -0.005
#    # m.bcs['top', 1] = True
#    m.bcs['right,left', 0] = True
#    m.bcs['bottom'] = True
#    #m.bcs['left', 0] = True
#    #m.bcs['bottom,top', 1] = True
#    #m.bcs['E'] = True
#
#    u = m.solve()  # (verbose = True)
#    #u = m.nsolve(verbose = True, f_tol=5e-6)
#    sigma = m.sigma
#
#    # View
#    from fempy.view import FempyView
#    #d.coors += u*500  # add displacements to mesh
#    view = FempyView(d, mesh_visible=True)
#    view.cell_scalars(sigma[:, :, 1, 1], name='Syy', legend=True)
#    # view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')

if __name__ == '__main__':
    import pytest
    pytest.main(str(__file__) + ' -v')  # Run tests from current file