# -*- coding: utf-8 -*-
"""
Created on Sun Jun 23 09:22:00 2013

@author: mwojc
"""
import numpy as np
from tvtk.api import tvtk
from mayavi.api import Engine
from mayavi.sources.api import VTKDataSource
import mayavi.modules.api as modules
import mayavi.filters.api as filters


class FempyView(object):
    def __init__(self, points, cells,
                 outline_visible=False,
                 mesh_visible=True):
        # Create dataset
        if points.shape[1] == 2:  # 2D
            # stack zeros to 2D array - tvtk always wants 3D data
            points = np.hstack((points, np.zeros((len(points), 1))))
            # handle 6-noded triangles
            if cells.shape[1] == 6:
                cells = cells[:, [0, 3, 1, 4, 2, 5]]
            mesh = tvtk.PolyData(points=points, polys=cells)
        elif points.shape[1] == 3:  # 3D
            # only 4-noded unstructured tetrahedra work ok for sure
            mesh = tvtk.UnstructuredGrid(points=points)
            mesh.set_cells(tvtk.Tetra().cell_type, cells)
        source = VTKDataSource(data=mesh)

        # Create mayavi engine, scene and viewer
        engine = Engine()
        engine.add_source(source)
        engine.start()
        scene = engine.scenes[0]
        scene.scene.background = (1.0, 1.0, 1.0)
        scene.scene.foreground = (0.0, 0.0, 0.0)
        viewer = engine.get_viewer(scene)
        viewer.size = (640, 640)

        # Outline view
        outline = modules.Outline()
        outline.name = u'Outline'
        engine.add_module(outline)  # added to engine
        outline.actor.property.line_width = 1
        outline.visible = outline_visible

        # Mesh view
        meshview = modules.Surface()
        meshview.name = u'Mesh'
        engine.add_module(meshview)  # added to engine
        meshview.actor.property.representation = 'wireframe'
        meshview.actor.property.line_width = 1
        meshview.actor.mapper.scalar_visibility = False  # do not colorize!
        meshview.visible = mesh_visible

        # Populating class
        self.mesh = mesh
        self.source = source
        self.engine = engine
        self.scene = scene
        self.viewer = viewer
        self.meshview = meshview
        self.outline = outline

    def point_scalars(self, scalars, name='scalars'):
        """
        Assigns scalars to mesh points
        """
        self.mesh.point_data.scalars = scalars
        self.mesh.point_data.scalars.name = name
        self.mesh.modified()
        try:
            self.psview
        except AttributeError:
            self.psview = modules.Surface()
            self.engine.add_module(self.psview)  # added to engine
        self.psview.name = name

    def cell_scalars(self, scalars, name='scalars'):
        """
        Assigns scalars to mesh cells
        """
        self.mesh.cell_data.scalars = scalars
        self.mesh.cell_data.scalars.name = name
        self.mesh.modified()
        try:
            self.csview
        except AttributeError:
            self.csview = modules.Surface()
            self.engine.add_module(self.csview)  # added to engine
        self.csview.name = name

    def cell_vectors(self, vectors, name='vectors',
                     scale_factor=1.,
                     color_mode='vector_coloring'):
        """
        Assigns vectors to mesh cells
        """
        if vectors.shape[1] == 2:  # 2D
            # stack zeros to 2D array - tvtk always wants 3D data
            vectors = np.hstack((vectors, np.zeros((len(vectors), 1))))
        self.mesh.cell_data.vectors = vectors
        self.mesh.cell_data.vectors.name = name
        self.mesh.modified()
        try:
            self.cvview
        except AttributeError:
            celltopoint = filters.CellToPointData()
            self.engine.add_filter(celltopoint)  # , self.source)
            self.cvview = modules.Vectors()
            self.engine.add_module(self.cvview)  # , celltopoint)
        self.cvview.name = name
        self.cvview.glyph.glyph.scale_factor = scale_factor
        self.cvview.glyph.color_mode = color_mode


# MATPLOTLIB PLOT FUNCTIONS
import matplotlib.pyplot as plt
import pylab


def pylab_plot(coors, z, u=None, bcs=None, n=300, label=''):
    if u is not None:
        coorsu = coors+u
    else:
        coorsu = coors
    x = coorsu.T[0]
    y = coorsu.T[1]
    xi = np.linspace(x.min(), x.max(), n)
    yi = np.linspace(y.min(), y.max(), n)
    zi = pylab.griddata(x, y, z, xi, yi)  # ,interp='linear')

    plt.imshow(zi, interpolation='bicubic', origin='lower',
               cmap=pylab.cm.RdYlGn_r,
               extent=(x.min(), x.max(), y.min(), y.max()))
    plt.contour(xi, yi, zi, 10, colors=['black'])
    if bcs is not None:    
        bcs = coorsu[bcs]    
        plt.scatter(bcs.T[0], bcs.T[1], c='r')
    plt.axis('scaled')
    plt.xlim(x.min()-0.2*abs(x.min()), x.max()+0.2*abs(x.max()))
    plt.ylim(y.min()-0.2*abs(y.min()), y.max()+0.2*abs(y.max()))
    plt.xlabel(label)

    plt.show()
