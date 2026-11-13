# -*- coding: utf-8 -*-
"""
Axisymmetric viscoelastic dynamics: rectangle fixed at the bottom, loaded
on top by a short pressure pulse (linear ramp up to t = 0.1, then removed),
and integrated in time with the BDF solver up to t = 0.3.

@author: mwojc
"""
from fempy.geometry.shapes import Rectangle
from fempy.models.viscoelastic import ViscoElastic


class Visco(ViscoElastic):
    def rhs_update(self):
        t = self.time
        self._elastic.p['top'] = 10*t if t < 0.1 else 0.


d = Rectangle().gmsh.domain()
m = Visco(d)
m.ev(20000, 0.2, 0.001, 0.001)  # E, v, tauK, tauG
m.rho(2.)
m.bcsv['bottom'] = True
m.bcsu['bottom'] = True
m.time1 = 0.3
m.solve(verbose=True, atol=1e-4, max_step=0.005)
m.preview('u', 100)
# m.preview_dump('viscoelastic', 'all', 100)  # save results to files
