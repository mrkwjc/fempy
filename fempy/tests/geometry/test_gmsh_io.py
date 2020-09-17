# -*- coding: utf-8 -*-
import pytest
from fempy.geometry import gmsh_io
from fempy.tests import testdata
from fempy.backends import np, numpy


class Test_Dump_and_Preview(object):
    def test_2D_model_preview(self):
        from fempy.geometry import Rectangle
        from fempy.models.elastic import PlaneStrain

        # 2D
        d = Rectangle(elsize=0.025).gmsh.domain(order=1)
        m = PlaneStrain(d)
        m.ev(20000, 0.3)
        # gravity
        m.rho[:] = 2.
        m.gravity[:] = [0., -9.81]
        # pressures
        m.qi['right'] = [-10, 0.]
        m.p['left'] = -10.
        # dirichlet bcs
        m.u['top', 1] = -0.0005
        m.bcs['top', 1] = True
        m.bcs['bottom'] = True

        m.solve()
        # m.preview()
        data, nfields = gmsh_io.prepare_model_data(m, 'all')
        gmsh_io._preview(*data + ('-parse_and_exit',))  # no display

    def test_3D_model_preview(self):
        pytest.importorskip("pygmsh")
        from fempy.models.elastic import LinearElastic
        # 3D
        from fempy.geometry import Gmsh
        from pygmsh.built_in import Geometry
        pg = Geometry()
        pg.add_box(0, 0.3, 0, 0.1, 0, 0.1, 0.0125)
        g = Gmsh(pg, entities={2: {19: 'right',
                                   20: 'top',
                                   21: 'front',
                                   22: 'back',
                                   23: 'bottom',
                                   24: 'left'}})
        d = g.domain(order=1)
        m = LinearElastic(d)
        m.ev(20000, 0.3)
        # gravity
        m.rho[:] = 2.
        m.gravity[:] = [0., 0., -9.81]
        # pressures
        m.qi['right'] = [-10, 0., 0.]
        m.p['left'] = -10.
        # dirichlet bcs
        m.u['top', 1] = -0.0005
        m.bcs['top', 1] = True
        m.bcs['bottom'] = True

        m.solve()
        data, nfields = gmsh_io.prepare_model_data(m, 'all')
        gmsh_io._preview(*data + ('-parse_and_exit',))  # no display
        # m.preview_dump('test.msh', 'all', ascii=True)


class Test_Fields_Preview(object):
    coors = numpy.loadtxt(testdata + 'paraboloid6n.coors')
    conec = numpy.loadtxt(testdata + 'paraboloid6n.conec', dtype=int)
    from fempy.domain.domain import Surface3D
    domain = Surface3D(coors, conec, 'tria6')

    def test_nfield_preview(self):
        # gmsh_io.preview_field(self.domain.coors)
        # gmsh_io.preview_field(self.domain.ndeg)
        # No preview
        gmsh_io.preview_field(self.domain.coors, opts=('-parse_and_exit',))
        gmsh_io.preview_field(self.domain.ndeg, opts=('-parse_and_exit',))

    def test_gfield_preview(self):
        # gmsh_io.preview_field(self.domain.gvol)
        # gmsh_io.preview_field(self.domain.normal)
        # No preview
        gmsh_io.preview_field(self.domain.gvol, opts=('-parse_and_exit',))
        gmsh_io.preview_field(self.domain.normal, opts=('-parse_and_exit',))

    def test_efield_preview(self):
        from fempy.fields.efields import eField
        evol = eField(self.domain, self.domain.evol)
        enormal = eField(self.domain, self.domain.normal)
        # gmsh_io.preview_field(evol)
        # gmsh_io.preview_field(enormal)
        # No preview
        gmsh_io.preview_field(evol, opts=('-parse_and_exit',))
        gmsh_io.preview_field(enormal, opts=('-parse_and_exit',))


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
