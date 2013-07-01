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
        Assigns scalars to mesh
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
        Assigns scalars to mesh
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
        
#from mayavi import mlab
#mlab.pipeline.surface(mesh)
