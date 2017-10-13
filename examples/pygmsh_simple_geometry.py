from pygmsh import Geometry

from fempy.geometry import Gmsh
from fempy.models.elastic import LinearElastic
from fempy.geometry.gmsh_io import preview_fields

# Geometry and domain
pg = Geometry()
c1 = pg.add_circle([0., 0., 0.], 1., 0.25)
c2 = pg.add_circle([0., 0., 0.], 5., 1, holes=[c1])
t1, v1, l1 = pg.extrude(c1.plane_surface, [0, 0, 3.])
t2, v2, l2 = pg.extrude(c2.plane_surface, [0, 0, 3.])
g = Gmsh(pg, entities={3: {1: 'c1',
                           2: 'c2'},
                       2: {5:  'c1_bottom',
                           10: 'c2_bottom',
                           27: 'c1_top',
                           59: 'c2_top',
                           18: 'c1_side',
                           22: 'c1_side',
                           26: 'c1_side',
                           38: 'c2_side',
                           42: 'c2_side',
                           46: 'c2_side'
                           }
                       }
         )
g.preview()

#d = g.domain(1)

## Model
#m = LinearElastic(d)
#m.ev(20000., 0.3)

## Dirichlet boundary conditions
#m.bcs['c1_bottom + c2_bottom'] = True
## m.bcs['c2_side'] = True

## Thermal load
#from fempy.fields.algebra import tensordot
#from fempy.fields.gfields import gTensor
#from fempy.fields.operators import lform, small_strain
#alpha = 1e-4 * gTensor(d, [[1., 0, 0], [0, 1, 0], [0, 0, 1]])
#dT = 3.
#eps_dT = alpha * dT
#sigma_dT = tensordot(m.cijkl, eps_dT)
#m.f[:] += lform(sigma_dT, small_strain(m.u))

## Solve
#m.solve()

## Preview
#preview_fields([m.u, m.sigma], ['u [m]', 'stress [kPa]'])
