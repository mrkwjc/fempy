from esys.escript.models import DarcyFlow
from esys.escript.pdetools import MaskFromBoundaryTag
from esys.escript import Scalar, Vector, Solution, saveVTK

#from esys.finley import MakeDomain
#from domains import Rectangle
#d = Rectangle(element_size=0.05)
#domain = MakeDomain(d)
#domain.write("quad.fly")
from esys.finley import ReadMesh
domain = ReadMesh('quad.fly')
flow = DarcyFlow(domain, verbose=True, solver="EVAL")

k = 1.
flow.setValue(permeability=k)

### FLUX FIXING
q_fixed = MaskFromBoundaryTag(domain, 'bottom') * [0, 1] + \
          MaskFromBoundaryTag(domain, 'top') * [0, 1]
flow.setValue(location_of_fixed_flux=q_fixed)
q0 = -q_fixed
p0 = Scalar(0.0, Solution(domain))

### PRESSURE FIXING
#p_fixed = MaskFromBoundaryTag(domain, 'bottom') * 1 + \
#          MaskFromBoundaryTag(domain, 'top') * 1
#flow.setValue(location_of_fixed_pressure=p_fixed)
#q0 = Vector(0.0, Solution(domain))
#p0 = MaskFromBoundaryTag(domain, 'top') * 1

#flow.getSolverOptionsFlux().setVerbosityOn()
flow.getSolverOptionsPressure().setVerbosityOn()
q, pp = flow.solve(q0, p0)

saveVTK("flow.vtu", velocity=q, pressure=pp)

import numpy as np
ppe = np.array(pp.toListOfTuples())
xxe = np.array(pp.getFunctionSpace().getX().toListOfTuples())