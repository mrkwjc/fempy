from meshpy.triangle import MeshInfo, build, write_gnuplot_mesh # only 1-st order
from numpy import *

mesh_info = MeshInfo()
mesh_info.set_points([
    (-1,-1), (1,-1), (1,1), (-1,1)
    ])
mesh_info.set_facets([
    [0,1], [1,2], [2,3], [3,0]
    ])
mesh_info.number_of_element_vertices = 6

mesh = build(mesh_info, max_volume=0.01)
savetxt('square.coors', array(mesh.points))
savetxt('square.conec', array(mesh.elements, dtype='int'), fmt='%i')
mesh.write_neu(open('square.neu', 'w'))
write_gnuplot_mesh('square.gnuplot', mesh)

#print "Mesh Points:"
#for i, p in enumerate(mesh.points):
    #print i, p
#print "Point numbers in tetrahedra:"
#for i, t in enumerate(mesh.elements):
    #print i, t
#mesh.write_vtk("test.vtk")