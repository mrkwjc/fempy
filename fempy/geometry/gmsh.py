# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np
import subprocess
import tempfile
import os

gext = ['.brep', '.brp',
        '.iges', '.igs',
        '.step', '.stp']

mext = ['.mesh']  # Medit files


class Gmsh(object):
    __eltypes = {1: (1, 'line2'),
                 2: (2, 'tria3'),
                 3: (2, 'quad4'),
                 4: (3, 'tetr4'),
                 5: (3, 'hexa8'),
                 6: (3, 'pris6'),
                 7: (3, 'pyra5'),
                 8: (1, 'line3'),
                 9: (2, 'tria6'),
                 10: (2, 'quad9'),
                 11: (3, 'tetr10'),
                 12: (3, 'hexa27'),
                 13: (3, 'pris18'),
                 14: (3, 'pyra14'),
                 15: (0, 'point'),
                 16: (2, 'quad8')}
    __meshio_eltypes = {
                'vertex':       15,
                'line':          1,
                'triangle':      2,
                'quad':          3,
                'tetra':         4,
                'hexahedron':    5,
                'wedge':         6,
                'pyramid':       7,
                'line3':         8,
                'triangle6':     9,
                'quad9':        10,
                'tetra10':      11,
                'hexahedron27': 12,
                'prism18':      13,
                'pyramid14':    14,
                'line4':        26,
                'quad16':       36,
                }
    __dims = {0: 'point', 1: 'curve', 2: 'surface', 3: 'volume'}

    def __init__(self, geometry, groups=None, entities=None,
                 custom=os.linesep, verbose=True):
        self.__groups = {}
        self.groups = {} if groups is None else groups
        self.entities = {} if entities is None else entities
        self.custom = custom
#        if geometry is None:  # create temporary geo file
#            geometry = self.__write_tempfile('', suffix='.geo')
        if isinstance(geometry, str):
            try:
                open(os.path.realpath(geometry), 'r')
                geometry = os.path.realpath(geometry)
                name, ext = os.path.splitext(geometry)
                if ext in ['.geo', '.msh']:
                    pass
                elif ext in gext:  # create temporary geo file
                    txt = 'Merge "%s";' % geometry
                    geometry = self.__write_tempfile(txt, suffix='.geo')
                elif ext in mext:  # Convert meshes to msh
                    sb = subprocess
                    try:
                        output = sb.check_output(['gmsh', '-3', geometry],
                                                 stderr=sb.STDOUT)
                    except sb.CalledProcessError, err:
                        if verbose:
                            print err.output
                        raise Exception("Unknown mesh type: %s" % ext)
                    geometry = name + '.msh'
                else:
                    raise ValueError("Unknown geometry type: %s" % ext)
            except IOError:
                from fempy.geometry import Geometry as FempyGeometry
                geometries = [FempyGeometry]
                try:
                    from pygmsh.built_in import Geometry as PygmshGeometry
                    geometries.append(PygmshGeometry)
                except:
                    pass
                if not isinstance(geometry, geometries):
                    raise ValueError("Unknown geometry type: %s" % geometry)
        self.geometry = geometry
        self.verbose = verbose
        self.options = GmshOptions()
        self.options_append = True
        self.custom_append = True

    def add_custom_line(self, line):
        line = str(line).strip()
        if not line.endswith(';'):
            line = line + ';'
        self.custom += line + os.linesep

    def domain(self, order=None, verbose=False):
        # Set options
        if order:
            if order in [1, 2]:
                self.options.Mesh.ElementOrder = order
            else:
                raise ValueError('Not supported order: %s' % order)
        self.verbose = verbose
        # Create fempy domain
        coors, conecs, etypes, egroups = self.__parse_msh()
        from fempy.domain import Domain, tools
        from fempy.domain.index import EIndex
        dim = max(conecs.keys())
        etype = list(set(etypes[dim]))
        if len(etype) > 1:
            raise TypeError("Mixed element types not supported: %s" % etype)
        else:
            etype = etype[0]
        conec = np.asarray(conecs[dim], dtype=int)
        conec = conec.reshape(conec.shape[-2:])  # for _parse_msh, _parse_msh_meshio compat
        lst = tools.unique_rows(conec, sort=True, strict=False)
        lst = np.nonzero(lst)[0]
        eidx = EIndex(conec, lst, coors)
#        # RENUMBER NODES - seems to not help...
#        dom = Domain(coors, conec, etype)
#        segments = dom.segments
#        segments = dom.eidx.nidx.g.lst[segments]
#        v = np.ones(len(segments), dtype=int)
#        from scipy import sparse
#        M = sparse.coo_matrix((v, segments.T), dtype=int).tocsr()
#        perm = sparse.csgraph.reverse_cuthill_mckee(M, symmetric_mode=True)
##        import pylab
##        M = M[perm]
##        M = M[:, perm]
##        pylab.spy(M, markersize=2)
#        coors = coors[perm]
#        iperm = np.zeros(len(perm), dtype=int)
#        iperm[perm] = np.arange(len(perm), dtype=int)
#        conec = iperm[conec]
#        for i in range(dim-1, -1, -1):
#            conecs[i] = iperm[np.asarray(conecs[i], dtype=np.int)]
#        # END RENUMBERING NODES
        dom = Domain(coors, eidx, etype)  # , egroups[dim])
        for key, gpos in egroups[dim].iteritems():
            dom.egroups.set_group_by_conec(key, conec[gpos], glob=True)
        faces = dom.faces
        for i in range(dim-1, -1, -1):
            if i in egroups:
                for key, gpos in egroups[i].iteritems():
                    fconec = np.asarray(conecs[i], dtype=np.int)
                    fconec = fconec.reshape(fconec.shape[-2:])[gpos] # compat
                    faces.egroups.set_group_by_conec(key, fconec, glob=True)
            faces = faces.faces
        dom.geometry = self.geometry
        return dom

    @property
    def geo(self):
        self.__groups.clear()
        g = self.geometry
        if isinstance(g, str):  # possibly .geo file
            name, ext = os.path.splitext(g)
            if ext == '.geo':
                string = open(g, 'r').read()
            else:  # msh file
                return ''
        elif isinstance(g, (tuple, list)):  # .geo and .msh file
            string = open(g[0], 'r').read()
        elif hasattr(g, 'get_code'):
            # Pygmsh only currently
            string = g.get_code()
        else:
            # Geometry object is assumed
            string = ''
            string += self.__points(g.points)
            string += self.__curves(g.points, g.curves)
            string += self.__surfaces(g.curves, g.surfaces)
            string += self.__physical_points(g.points)
            string += self.__physical_curves(g.curves)
            string += self.__physical_surfaces(g.surfaces)

        if self.custom_append:
            string += self.custom

        if self.options_append:
            string += self.options.options

        return string

    @property
    def msh(self):
        g = self.geometry
        if isinstance(g, str):  # possibly .msh file
            name, ext = os.path.splitext(g)
            if ext == '.msh':
                return open(g, 'r').read()
            else:
                pass  # assumed the string is a .geo file (read later)
        elif isinstance(g, (tuple, list)):  # .geo and .msh file
            return open(g[1], 'r').read()
        else:
            pass  # Geometry object is assumed

        gfn = self.__write_tempfile(self.geo)
        mfn = gfn+'.msh'
        try:
            output = subprocess.check_output(['gmsh', '-3', gfn],
                                             stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError, err:
            if self.verbose:
                print err.output
                #print err.returncode
            raise Exception('Mesh cannot be generated because of errors.')
#        if self.verbose:
#            print output
        mfn_file = open(mfn, 'r')
        m = mfn_file.read()
        mfn_file.close()
        os.remove(gfn)
        os.remove(mfn)
        return m

    def save(self, fname):
        import os
        name, ext = os.path.splitext(fname)
        if ext == '.geo':
            f = open(fname, 'w')
            f.write(self.geo)
            f.close()
        elif ext == '.msh':
            f = open(fname, 'w')
            f.write(self.msh)
            f.close()
        else:
            fg = open(fname+'.geo', 'w')
            fm = open(fname+'.msh', 'w')
            fg.write(self.geo)
            fm.write(self.msh)
            fg.close()
            fm.close()

    def preview(self, default='geomsh'):
        if default == 'geomsh':
            mfn = self.__write_tempfile(self.msh)
            gfn = self.__write_tempfile(self.geo)
            out = subprocess.call(['gmsh', gfn, mfn], stderr=subprocess.STDOUT)
            os.remove(mfn)
            os.remove(gfn)
        elif default == 'geo':
            gfn = self.__write_tempfile(self.geo)
            out = subprocess.call(['gmsh', gfn], stderr=subprocess.STDOUT)
            os.remove(gfn)
        elif default == 'msh':
            mfn = self.__write_tempfile(self.msh)
            out = subprocess.call(['gmsh', mfn], stderr=subprocess.STDOUT)
            os.remove(mfn)
        else:
            out = None
        return out

    def __write_tempfile(self, txt, suffix=''):
        f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        f.write(txt)
        name = f.name
        f.close()
        return name

    def __parse_msh(self):
        try:
            return self._parse_msh_meshio()
        except ImportError:
            pass
        # Read file
        msh = self.msh.split('\n')
        msh.reverse()
        line = msh.pop()
        while(line != '$Nodes'):        # Read until we find the nodes
            line = msh.pop()
        msh.pop()                       # Skip next line (number of nodes)
        coors = []
        line = msh.pop()
        while(line != '$EndNodes'):     # Read nodes
            coors += [map(float, line.split()[1:])]
            line = msh.pop()
        while(line != '$Elements'):     # Read until we find elements
            line = msh.pop()
        msh.pop()                       # Skip next line (number of elements)
        elinfo = []
        line = msh.pop()
        while(line != '$EndElements'):  # Read elements
            elinfo += [map(int, line.split()[1:])]
            line = msh.pop()
        # End read file
        # Coordinates - remove unnecessary dimensions (3D --> 2D mostly)
        from fempy.geometry import tools
        coors = tools.remove_dimensions(coors)
        # Parse elements

        def parse_line(el):
            dim, etype = self.__eltypes[el.pop(0)]
            ntags = el.pop(0)
            group = el.pop(0)
            entity = el.pop(0)
            for j in range(ntags-2):
                el.pop(0)  # skip other tags
            con = np.asarray(el) - 1
            return dim, etype, ntags, group, entity, con

        conecs = {}
        etypes = {}
        egroups = {}
        for i in range(len(elinfo)):
            el = elinfo.pop(0)
            dim, etype, ntags, group, entity, con = parse_line(el)
            if dim not in conecs:
                conecs[dim] = []
            if dim not in etypes:
                etypes[dim] = []
            if dim not in egroups:
                egroups[dim] = {}
            #####
            pi = len(conecs[dim])
            if pi == 0:
                conecs[dim].append(con)
                etypes[dim].append(etype)
            else:  # pi > 0
                pcon = conecs[dim][-1]
                if not np.array_equiv(pcon, con):  # if repeated elem
                    conecs[dim].append(con)
                    etypes[dim].append(etype)
                else:
                    pi -= 1
            # Get physical group
            try:
                group = self.__groups[dim][group-1]
            except:
                try:
                    group = self.groups[dim][group]
                except:
                    group = 'gmsh_physical_%s_%s' % (self.__dims[dim], group)
            # Add physical group
            try:
                egroups[dim][group].append(pi)
            except:
                egroups[dim][group] = [pi]
            # Get and add gmsh entity group
            try:
                entity = self.entities[dim][entity]
            except:
                entity = 'gmsh_%s_%s' % (self.__dims[dim], entity)
            try:
                if egroups[dim][entity][-1] != pi:
                    egroups[dim][entity].append(pi)
            except:
                egroups[dim][entity] = [pi]

        return coors, conecs, etypes, egroups

    def _parse_msh_meshio(self):
        import gmsh_io
        msh = self.msh
        mfn = self.__write_tempfile(msh, suffix='.msh')
        points, cells, point_data, cell_data, field_data = gmsh_io.read(mfn)
        os.remove(mfn)
        # Coordinates - remove unnecessary dimensions (3D --> 2D mostly)
        from fempy.geometry import tools
        coors = tools.remove_dimensions(points)
        conecs = {}
        etypes = {}
        egroups = {}
        for k, v in cells.iteritems():
            n = self.__meshio_eltypes[k]
            dim, etype = self.__eltypes[n]
            if dim not in conecs:
                conecs[dim] = []
            if dim not in etypes:
                etypes[dim] = []
            if dim not in egroups:
                egroups[dim] = {}
            conecs[dim].append(v)
            etypes[dim].append(etype)
            # Now geometrical groups
            gdata = cell_data[k]['geometrical']
            entities = np.unique(gdata)
            for en in entities:
                try:
                    entity = self.entities[dim][en]
                except:
                    entity = 'gmsh_%s_%s' % (self.__dims[dim], en)
                egroups[dim][entity] = np.nonzero(gdata == en)[0]
            # Now physical groups
            pdata = cell_data[k]['physical']
            if np.allclose(pdata, 0):
                continue  # do not add 0 physical group
            groups = np.unique(pdata)
            for gn in groups:
                try:
                    group = self.__groups[dim][gn - 1]  # -1 necessary here!
                except:
                    try:
                        group = self.groups[dim][gn]
                    except:
                        group = 'gmsh_physical_%s_%s' % (self.__dims[dim], gn)
                egroups[dim][group] = np.nonzero(pdata == gn)[0]
        return coors, conecs, etypes, egroups

    def __points(self, points):
        string = ''
        for i, point in enumerate(points):
            coors = point.coors.tolist().__str__()[1:-1]
            # if not hasattr(point, 'elsize'):
            if point.elsize is None:
                string += 'Point(%i) = {%s};\n' % (i+1, coors)
            else:
                elsize = point.elsize * point.elsize_factor
                #if hasattr(point, 'elsize_factor'):
                #    elsize = elsize * point.elsize_factor
                string += 'Point(%i) = {%s, %s};\n' % (i+1, coors, elsize)
        return string

    def __physical_points(self, points):
        groups = []
        towrite = {}
        for i, point in enumerate(points):
            for group in point.groups:
                if group not in groups:
                    groups += [group]
                    ip = len(groups)
                    towrite[ip] = [i+1]
                else:
                    ip = groups.index(group) + 1
                    towrite[ip] += [i+1]
        self.__groups[0] = groups  # Save groups
        string = ''
        for ip in sorted(towrite.keys()):
            pts = str(towrite[ip])[1:-1]
            string += 'Physical Point(%i) = {%s};\n' % (ip, pts)
        return string

    def __curves(self, points, curves):
        string = ''
        periodic = ''
        for i, curve in enumerate(curves):
            cname = curve.__class__.__name__
            if cname == 'Line':
                start = points.index(curve.start) + 1
                end = points.index(curve.end) + 1
                string += 'Line(%i) = {%i, %i};\n' % (i+1, start, end)
            elif cname == 'CircularArc':
                start = points.index(curve.start) + 1
                center = points.index(curve.center) + 1
                end = points.index(curve.end) + 1
                string += 'Circle(%i) = {%i, %i, %i};\n' \
                          % (i+1, start, center, end)
            elif cname == 'EllipticalArc':
                start = points.index(curve.start) + 1
                center = points.index(curve.center) + 1
                major = points.index(curve.major) + 1
                end = points.index(curve.end) + 1
                string += 'Ellipse(%i) = {%i, %i, %i, %i};\n' \
                          % (i+1, start, center, major, end)
            elif cname == 'Spline':
                pts = []
                for p in curve.points:
                    pts += [points.index(p) + 1]
                spts = str(pts)[1:-1]
                string += 'Spline(%i) = {%s};\n' \
                          % (i+1, spts)
            else:
                raise TypeError('Unknown curve type')
            # Handle periodic slaves
            if curve.slaves is not None:
                for slave, sign in curve.slaves.iteritems():
                    n = (curves.index(slave)+1) # * np.sign(sign)
                    ni = (i+1) * np.sign(sign)
                    periodic += 'Periodic Line {%i} = {%i};\n' % (n, ni)
        return string + periodic

    def __physical_curves(self, curves):
        groups = []
        #curves = self.geometry.curves
        towrite = {}
        for i, curve in enumerate(curves):
            for group in curve.groups:
                if group not in groups:
                    groups += [group]
                    ip = len(groups)
                    towrite[ip] = [(i+1) * curve.orientation]
                else:
                    ip = groups.index(group) + 1
                    towrite[ip] += [(i+1) * curve.orientation]
        string = ''
        self.__groups[1] = groups  # Save groups
        for ip in sorted(towrite.keys()):
            crv = str(towrite[ip])[1:-1]
            string += 'Physical Line(%i) = {%s};\n' % (ip, crv)
        return string

    def __surfaces(self, curves, surfaces):
        curve_loops = []
        lstring = ''
        sstring = ''
        for i, surface in enumerate(surfaces):
            # Line loops
            llst = []
            for loop in surface.loops:
                if loop not in curve_loops:
                    curve_loops += [loop]
                    icl = len(curve_loops)
                    clst = [(curves.index(c)+1)*o for c, o in zip(*loop)]
                    cstr = str(clst)[1:-1]
                    lstring += 'Line Loop(%i) = {%s};\n' % (icl, cstr)
                else:
                    icl = curve_loops.index(loop) + 1
                llst += [icl]
            # Surfaces
            lstr = str(llst)[1:-1]
            if surface.__class__.__name__ == 'PlaneSurface':
                sstring += 'Plane Surface(%i) = {%s};\n' % (i+1, lstr)
            else:
                raise TypeError('Unknown surface type')
        return lstring + sstring

    def __physical_surfaces(self, surfaces):
        groups = []
        towrite = {}
        for i, surface in enumerate(surfaces):
            for group in surface.groups:
                if group not in groups:
                    groups += [group]
                    ip = len(groups)
                    towrite[ip] = [i+1]
                else:
                    ip = groups.index(group) + 1
                    towrite[ip] += [i+1]
        string = ''
        self.__groups[2] = groups  # Save groups
        for ip in sorted(towrite.keys()):
            srf = str(towrite[ip])[1:-1]
            string += 'Physical Surface(%i) = {%s};\n' % (ip, srf)
        return string


class GmshOptions(object):
    class __General(object):
        AxesFormatX = '%.3g'
        # Number format for X-axis (in standard C form)
        AxesFormatY = '%.3g'
        # Number format for Y-axis (in standard C form)
        AxesFormatZ = '%.3g'
        # Number format for Z-axis (in standard C form)
        # ...
        # ...
    General = __General()

    class __Print(object):
        pass
        # ParameterCommand = "View.Clip=1; General.Clip0D=Print.Parameter;"
        # Command parsed when the print parameter is changed
        # Parameter = 0
        # Current value of the print parameter
        # ParameterFirst = -1
        # First value of print parameter in loop
        # ...
        # ...
    Print = __Print()

    class __Geometry(object):
        AutoCoherence = 1
        # Should all duplicate entities be automatically removed?
        Clip = 0
        # Enable clipping planes? (Plane[i]=2^i, i=0,...,5)
        CopyMeshingMethod = 0
        # Copy meshing method (unstructured or transfinite) when
        # duplicating geometrical entities?
        ExactExtrusion = 1
        # Use exact extrusion formula in interpolations (set to 0 to allow
        # geometrical transformations of extruded entities)
        ExtrudeReturnLateralEntities = 1
        # Add lateral entities in lists returned by extrusion commands?
        ExtrudeSplinePoints = 5
        # Number of control points for splines created during extrusion
        HideCompounds = 1
        # Hide entities that make up compound entities?
        HighlightOrphans = 0
        # Highlight orphan entities (lines connected to a single
        # surface, etc.)?
        LabelType = 1
        # Type of entity label (1=elementary number, 2=physical number)
        Light = 1
        # Enable lighting for the geometry
        LightTwoSide = 1
        # Light both sides of surfaces (leads to slower rendering)
        Lines = 1
        # Display geometry curves?
        LineNumbers = 0
        # Display curve numbers?
        LineSelectWidth = 2
        # Display width of selected lines (in pixels)
        LineType = 0
        # Display lines as solid color segments (0), 3D cylinders (1)
        # or tapered cylinders (2)
        LineWidth = 2
        # Display width of lines (in pixels)
        MatchGeomAndMesh = 0
        # Matches geometries and meshes
        Normals = 0
        # Display size of normal vectors (in pixels)
        NumSubEdges = 20
        # Number of edge subdivisions between control points when
        # displaying curves
#        OCCFixDegenerated = 0
#        # Fix degenerated edges/faces in STEP, IGES and BRep models
#        OCCFixSmallEdges = 0
#        # Fix small edges in STEP, IGES and BRep models
#        OCCFixSmallFaces = 0
#        # Fix small faces in STEP, IGES and BRep models
#        OCCSewFaces = 0
#        # Sew faces in STEP, IGES and BRep models
#        OCCConnectFaces = 0
        # Cut and connect faces in STEP, IGES and BRep models
        OffsetX = 0
        # Model display offset along X-axis (in model coordinates)
        OffsetY = 0
        # Model display offset along Y-axis (in model coordinates)
        OffsetZ = 0
        # Model display offset along Z-axis (in model coordinates)
        OldCircle = 0
        # Use old circle description (compatibility option for old
        # Gmsh geometries)
        OldRuledSurface = 0
        # Use old 3-sided ruled surface interpolation (compatibility option
        # for old Gmsh geometries)
        OldNewReg = 1
        # Use old newreg definition for geometrical transformations
        # (compatibility option for old Gmsh geometries)
        Points = 1
        # Display geometry points?
        PointNumbers = 0
        # Display points numbers?
        PointSelectSize = 5
        # Display size of selected points (in pixels)
        PointSize = 4
        # Display size of points (in pixels)
        PointType = 0
        # Display points as solid color dots (0) or 3D spheres (1)
        ScalingFactor = 1
        # Global geometry scaling factor
        OrientedPhysicals = 1
        # Use sign of elementary entity in physical definition as
        # orientation indicator
        SnapX = 0.1
        # Snapping grid spacing along the X-axis
        SnapY = 0.1
        # Snapping grid spacing along the Y-axis
        SnapZ = 0.1
        # Snapping grid spacing along the Z-axis
        Surfaces = 0
        # Display geometry surfaces?
        SurfaceNumbers = 0
        # Display surface numbers?
        SurfaceType = 2
        # Surface display type (0=cross, 1=wireframe, 2=solid)
        Tangents = 0
        # Display size of tangent vectors (in pixels)
        Tolerance = 1e-06
        # Geometrical tolerance
        Transform = 0
        # Transform model display coordinates (0=no, 1=scale)
        TransformXX = 1
        # Element (1,1) of the 3x3 model display transformation matrix
        TransformXY = 0
        # Element (1,2) of the 3x3 model display transformation matrix
        TransformXZ = 0
        # Element (1,3) of the 3x3 model display transformation matrix
        TransformYX = 0
        # Element (2,1) of the 3x3 model display transformation matrix
        TransformYY = 1
        # Element (2,2) of the 3x3 model display transformation matrix
        TransformYZ = 0
        # Element (2,3) of the 3x3 model display transformation matrix
        TransformZX = 0
        # Element (3,1) of the 3x3 model display transformation matrix
        TransformZY = 0
        # Element (3,2) of the 3x3 model display transformation matrix
        TransformZZ = 1
        # Element (3,3) of the 3x3 model display transformation matrix
        Volumes = 0
        # Display geometry volumes? (not implemented yet)
        VolumeNumbers = 0
        # Display volume numbers? (not implemented yet)

        class __Color(object):
            Points = [90, 90, 90]
            # Normal geometry point color
            Lines = [0, 0, 255]
            # Normal geometry curve color
            Surfaces = [128, 128, 128]
            # Normal geometry surface color
            Volumes = [255, 255, 0]
            # Normal geometry volume color
            Selection = [255, 0, 0]
            # Selected geometry color
            HighlightZero = [255, 0, 0]
            # Highlight 0 color
            HighlightOne = [255, 150, 0]
            # Highlight 1 color
            HighlightTwo = [255, 255, 0]
            # Highlight 2 color
            Tangents = [255, 255, 0]
            # Tangent geometry vectors color
            Normals = [255, 0, 0]
            # Normal geometry vectors color
            Projection = [0, 255, 0]
            # Projection surface color
        Color = __Color()
    Geometry = __Geometry()

    class __Mesh(object):
        Algorithm = 2
        # 2D mesh algorithm (1=MeshAdapt, 2=Automatic, 5=Delaunay, 6=Frontal,
        # 7=bamg, 8=delquad)
        Algorithm3D = 1
        # 3D mesh algorithm (1=Delaunay, 4=Frontal, 5=Frontal Delaunay,
        # 6=Frontal Hex, 7=MMG3D, 9=R-tree)
        AngleSmoothNormals = 30
        # Threshold angle below which normals are not smoothed
        AnisoMax = 1e+33
        # Maximum anisotropy of the mesh
        AllowSwapAngle = 10
        # Threshold angle (in degrees) between faces normals under which
        # we allow an edge swap
        BdfFieldFormat = 1
        # Field format for Nastran BDF files (0=free, 1=small, 2=large)
        Binary = 0
        # Write mesh files in binary format (if possible)
        # Bunin = 0
        # Apply Bunin optimization on quad meshes (the parameter is the
        # maximal size of a cavity that may be remeshed)
        Lloyd = 0
        # Apply lloyd optimization on surface meshes
        SmoothCrossField = 0
        # Apply n barycentric smoothing passes to the cross field
        CgnsImportOrder = 1
        # Enable the creation of high-order mesh from CGNS structured
        # meshes(1, 2, 4, 8, ...)
        ChacoArchitecture = 1
        # (Adv. Chaco): Parallel architecture topology (0=hypercube,
        # 1-3=mesh dimensions)
        ChacoEigensolver = 1
        # (Adv. Chaco): Type of eigensolver for a spectral algorithm
        # (0=Lanczos, 1=Multilevel RQI/Symmlq)
        ChacoEigTol = 0.001
        # (Adv. Chaco): Tolerance of the eigensolver for spectral or
        # multilevel-KL algorithms
        ChacoGlobalMethod = 1
        # Chaco partitioning algorithm (1=Multilevel-KL, 2=Spectral,
        # 4=Linear, 5=Random, 6=Scattered)
        ChacoHypercubeDim = 0
        # (Adv. Chaco): Dimensional partitioning for a hypercube topology
        ChacoLocalMethod = 1
        # (Adv. Chaco): Local partitioning algorithm
        ChacoMeshDim1 = 1
        # (Adv. Chaco): Number of partitions in the first dimension of
        # a mesh topology
        ChacoMeshDim2 = 1
        # (Adv. Chaco): Number of partitions in the second dimension of
        # a mesh topology
        ChacoMeshDim3 = 1
        # (Adv. Chaco): Number of partitions in the third dimension of
        # a mesh topology
        ChacoPartitionSection = 1
        # (Adv. Chaco): Partition by (1=bisection, 2=quadrisection,
        # 3=octasection)
        ChacoSeed = 7.65432e+06
        # (Adv. Chaco): Seed for random number generator
        ChacoVMax = 250
        # (Adv. Chaco): Maximum vertices in a coarse graph (for multilevel-KL
        # algorithm and Multilevel RQI/Symmlq eigensolver)
        ChacoParamINTERNAL_VERTICES = 0
        # (Adv. Chaco): Parameter INTERNAL_VERTICES
        ChacoParamREFINE_MAP = 1
        # (Adv. Chaco): Parameter REFINE_MAP
        ChacoParamREFINE_PARTITION = 0
        # (Adv. Chaco): Parameter REFINE_PARTITION
        ChacoParamTERMINAL_PROPOGATION = 0
        # (Adv. Chaco): Parameter TERMINAL_PROPOGATION
        CharacteristicLengthExtendFromBoundary = 1
        # Extend computation of mesh element sizes from the boundaries
        # into the surfaces/volumes
        CharacteristicLengthFactor = 1
        # Factor applied to all mesh element sizes
        CharacteristicLengthMin = 0
        # Minimum mesh element size
        CharacteristicLengthMax = 1e+22
        # Maximum mesh element size
        CharacteristicLengthFromCurvature = 0
        # Automatically compute mesh element sizes from
        # curvature (experimental)
        CharacteristicLengthFromPoints = 1
        # Compute mesh element sizes from values given at geometry points
        Clip = 0
        # Enable clipping planes? (Plane[i]=2^i, i=0,...,5)
        ColorCarousel = 2  # M.W. 1 by default
        # Mesh coloring (0=by element type, 1=by elementary entity,
        # 2=by physical entity, 3=by partition)
        CpuTime = 0
        # CPU time (in seconds) for the generation of the current mesh
        # (read-only)
        DrawSkinOnly = 0
        # Draw only the skin of 3D meshes?
        Dual = 0
        # Display the dual mesh obtained by barycentric subdivision
        ElementOrder = 1
        # Element order (1=linear elements, N (<6) = elements of higher order)
        Explode = 1
        # Element shrinking factor (between 0 and 1)
            # FlexibleTransfinite = 0
            # Allow transfinite contraints to be modified for Blossom or by
            # global mesh size factor
        Format = 10
        # Mesh output format (1=msh, 2=unv, 10=automatic, 19=vrml, 27=stl,
        # 30=mesh, 31=bdf, 32=cgns, 33=med, 40=ply2)
        Hexahedra = 1
        # Display mesh hexahedra?
        HighOrderNumLayers = 6
        # Number of high order mesh elements to consider for optimization
        HighOrderOptimize = 0
        # Optimize high order meshes?
        HighOrderPoissonRatio = 0.33
        # Poisson ratio of the material used in the elastic smoother
        # for high order meshes. Must be between -1.0 and 0.5, excluded
            # HighOrderThresholdMin = 0.1
            # Minimum threshold for high order element optimization
            # HighOrderThresholdMax = 2
            # Maximum threshold for high order element optimization
        LabelSampling = 1
        # Label sampling rate (display one label every
        # `LabelSampling' elements)
        LabelType = 0
        # Type of element label (0=element number, 1=elementary entity number,
        # 2=physical entity number, 3=partition number, 4=coordinates)
        LcIntegrationPrecision = 1e-09
        # Accuracy of evaluation of the LC field for 1D mesh generation
        Light = 1
        # Enable lighting for the mesh
        LightLines = 1
        # Enable lighting for mesh lines (element edges)
        LightTwoSide = 1
        # Light both sides of surfaces (leads to slower rendering)
        Lines = 0
        # Display mesh lines (1D elements)?
        LineNumbers = 0
        # Display mesh line numbers?
        LineWidth = 1
        # Display width of mesh lines (in pixels)
        MeshOnlyVisible = 0
        # Mesh only visible entities (experimental: use with caution!)
        MetisAlgorithm = 1
        # METIS partitioning algorithm (1=Recursive, 2=K-way, 3=Nodal weight)
        MetisEdgeMatching = 3
        # (Adv. METIS): Determines the matching type (1=Random, 2=Heavy-Edge,
        # 3=Sorted Heavy-Edge)
        MetisRefinementAlgorithm = 3
        # (Adv. METIS): Algorithm for k-way refinement (1=Random, 2=Greedy,
        # 3=Random with minimized connectivity)
        MinimumCirclePoints = 7
        # Minimum number of points used to mesh a circle
        MinimumCurvePoints = 3
        # Minimum number of points used to mesh a (non-straight) curve
        MshFileVersion = 2.2
        # Version of the MSH file format to use
        MshFilePartitioned = 0
        # Split MSH file by mesh partition (0: no, 1: yes,
        # 2: create physicals by partition)
        # MultiplePassesMeshes = 0
        # Do a first simple mesh and use it for complex background
        # meshes (curvatures...)
        PartitionHexWeight = 1
        # Weight of hexahedral element for METIS load balancing
        PartitionPrismWeight = 1
        # Weight of prismatic element (wedge) for METIS load balancing
        PartitionPyramidWeight = 1
        # Weight of pyramidal element for METIS load balancing
        PartitionQuadWeight = 1
        # Weight of quadrangle for METIS load balancing
        PartitionTetWeight = 1
        # Weight of tetrahedral element for METIS load balancing
        PartitionTriWeight = 1
        # Weight of triangle for METIS load balancing
        NbHexahedra = 0
        # Number of hexahedra in the current mesh (read-only)
        NbNodes = 0
        # Number of nodes in the current mesh (read-only)
        NbPartitions = 1
        # Number of partitions
        NbPrisms = 0
        # Number of prisms in the current mesh (read-only)
        NbPyramids = 0
        # Number of pyramids in the current mesh (read-only)
        NbQuadrangles = 0
        # Number of quadrangles in the current mesh (read-only)
        NbTetrahedra = 0
        # Number of tetrahedra in the current mesh (read-only)
        NbTriangles = 0
        # Number of triangles in the current mesh (read-only)
        Normals = 0
        # Display size of normal vectors (in pixels)
        NumSubEdges = 2
        # Number of edge subdivisions when displaying high order elements
        Optimize = 1  # M.W.
        # Optimize the mesh to improve the quality of tetrahedral elements
        OptimizeNetgen = 0
        # Optimize the mesh using Netgen to improve the quality of
        # tetrahedral elements
        Partitioner = 2
        # Partitioner software (1=Chacho, 2=METIS)
        Points = 0  # M,W,
        # Display mesh vertices (nodes)?
        PointNumbers = 0
        # Display mesh node numbers?
        PointSize = 4
        # Display size of mesh vertices (in pixels)
        PointType = 0
        # Display mesh vertices as solid color dots (0) or 3D spheres (1)
        Prisms = 1
        # Display mesh prisms?
        Pyramids = 1
        # Display mesh pyramids?
        Quadrangles = 1
        # Display mesh quadrangles?
        QualityInf = 0
        # Only display elements whose quality measure is greater
        # than QualityInf
        QualitySup = 0
        # Only display elements whose quality measure is smaller
        # than QualitySup
        QualityType = 2
        # Type of quality measure (0=gamma~vol/sum_face/max_edge,
        # 1=eta~vol^(2/3)/sum_edge^2, 2=rho~min_edge/max_edge)
        RadiusInf = 0
        # Only display elements whose longest edge is greater than RadiusInf
        RadiusSup = 0
        # Only display elements whose longest edge is smaller than RadiusSup
        RandomFactor = 1e-09
        # Random factor used in the 2D meshing algorithm (should be
        # increased if RandomFactor * size(triangle)/size(model) approaches
        # machine accuracy)
        IgnorePartitionBoundary = 0
        # Ignore partitions boundaries (0=no, 1=yes)
        RecombinationAlgorithm = 1
        # Mesh recombination algorithm (0=standard, 1=blossom)
        RecombineAll = 0
        # Apply recombination algorithm to all surfaces,
        # ignoring per-surface spec
        Recombine3DAll = 0
        # Apply recombination3D algorithm to all volumes,
        # ignoring per-volume spec
            # DoRecombinationTest = 0
            # Apply recombination algorithm for test
            # RecombinationTestHorizStart = 1
            # Depth start
            # RecombinationTestNoGreedyStart = 0
            # No greedy (global) strategies
            # RecombinationTestNewStart = 0
            # New strategies
        RemeshAlgorithm = 0
        # Remeshing algorithm (0=no split, 1=automatic, 2=automatic only
        # with metis)
        RemeshParametrization = 4
        # Remeshing using discrete parametrization (0=harmonic_circle,
        # 1=conformal_spectral, 2=rbf, 3=harmonic_plane, 4=convex_circle,
        # 5=convex_plane, 6=harmonic square, 7=conformal_fe
        RefineSteps = 10
        # Number of refinement steps in the MeshAdapt-based 2D algorithms
        # Remove4Triangles = 0
        # Try to remove nodes surrounded by 4 triangles in 2D triangular meshes
        # ReverseAllNormals = 0
        # Reverse all the mesh normals (for display)
        SaveAll = 0
        # Ignore Physical definitions and save all elements
        SaveElementTagType = 1
        # Type of the element tag saved in mesh formats that don't
        # support saving physical or partition ids (1=elementary, 2=physical,
        # 3=partition)
        SaveParametric = 0
        # Save parametric coordinates of nodes
        SaveGroupsOfNodes = 0
        # Save groups of nodes for each physical line and surface
        # (UNV mesh format only)
        ScalingFactor = 1
        # Global scaling factor applied to the saved mesh
        SecondOrderExperimental = 0
        # Use experimental code to generate second order mesh
        SecondOrderIncomplete = 0
        # Create incomplete second order elements? (8-node quads,
        # 20-node hexas, etc.)
        SecondOrderLinear = 0
        # Should second order vertices simply be created by
        # linear interpolation?
        Smoothing = 1
        # Number of smoothing steps applied to the final mesh
        SmoothNormals = 0
        # Smooth the mesh normals?
        SmoothRatio = 1.8
        # Ratio between mesh sizes at vertices of a same edeg (used in BAMG)
        SubdivisionAlgorithm = 0
        # Mesh subdivision algorithm (0=none, 1=all quadrangles,
        # 2=all hexahedra)
        SurfaceEdges = 1
        # Display edges of surface mesh?
        SurfaceFaces = 1  # M.W.
        # Display faces of surface mesh?
        SurfaceNumbers = 0
        # Display surface mesh element numbers?
        SwitchElementTags = 0
        # Invert elementary and physical tags when reading the mesh
        Tangents = 0
        # Display size of tangent vectors (in pixels)
        Tetrahedra = 1
        # Display mesh tetrahedra?
        ToleranceEdgeLength = 0
        # Skip a model edge in mesh generation if its length is less than
        # user's defined tolerance
        Triangles = 1
        # Display mesh triangles?
        VolumeEdges = 1
        # Display edges of volume mesh?
        VolumeFaces = 0
        # Display faces of volume mesh?
        VolumeNumbers = 0
        # Display volume mesh element numbers?
        Voronoi = 0
        # Display the voronoi diagram
        ZoneDefinition = 0
        # Method for defining a zone (0=single zone, 1=by partition,
        # 2=by physical)

        class __Color(object):
            Points = [0, 0, 255]
            # Mesh node color
            PointsSup = [255, 0, 255]
            # Second order mesh node color
            Lines = [0, 0, 0]
            # Mesh line color
            Triangles = [160, 150, 255]
            # Mesh triangle color (if ColorCarousel=0)
            Quadrangles = [130, 120, 255]
            # Mesh quadrangle color (if ColorCarousel=0)
            Tetrahedra = [160, 150, 255]
            # Mesh tetrahedron color (if ColorCarousel=0)
            Hexahedra = [130, 120, 255]
            # Mesh hexahedron color (if ColorCarousel=0)
            Prisms = [232, 210, 23]
            # Mesh prism color (if ColorCarousel=0)
            Pyramids = [217, 113, 38]
            # Mesh pyramid color (if ColorCarousel=0)
            Tangents = [255, 255, 0]
            # Tangent mesh vector color
            Normals = [255, 0, 0]
            # Normal mesh vector color
            Zero = [255, 120, 0]
            # Color 0 in color carousel
            One = [0, 255, 132]
            # Color 1 in color carousel
            Two = [255, 160, 0]
            # Color 2 in color carousel
            Three = [0, 255, 192]
            # Color 3 in color carousel
            Four = [255, 200, 0]
            # Color 4 in color carousel
            Five = [0, 216, 255]
            # Color 5 in color carousel
            Six = [255, 240, 0]
            # Color 6 in color carousel
            Seven = [0, 176, 255]
            # Color 7 in color carousel
            Eight = [228, 255, 0]
            # Color 8 in color carousel
            Nine = [0, 116, 255]
            # Color 9 in color carousel
            Ten = [188, 255, 0]
            # Color 10 in color carousel
            Eleven = [0, 76, 255]
            # Color 11 in color carousel
            Twelve = [148, 255, 0]
            # Color 12 in color carousel
            Thirteen = [24, 0, 255]
            # Color 13 in color carousel
            Fourteen = [108, 255, 0]
            # Color 14 in color carousel
            Fifteen = [84, 0, 255]
            # Color 15 in color carousel
            Sixteen = [68, 255, 0]
            # Color 16 in color carousel
            Seventeen = [104, 0, 255]
            # Color 17 in color carousel
            Eighteen = [0, 255, 52]
            # Color 18 in color carousel
            Nineteen = [184, 0, 255]
            # Color 19 in color carousel
        Color = __Color()
    Mesh = __Mesh()

    class __Solver(object):
        Executable0 = ''
        # System command to launch solver 0
        Executable1 = ''
        # System command to launch solver 1
        Executable2 = ''
        # System command to launch solver 2
        # ...
        # ...
    Solver = __Solver()

    class __PostProcessing(object):
        AnimationDelay = 0.1
        # Delay (in seconds) between frames in automatic animation mode
        AnimationCycle = 0
        # Cycle through time steps (0) or views (1) for animations
        AnimationStep = 1
        # Step increment for animations
        # ...
        # ...
    PostProcessing = __PostProcessing()

    class __View(object):
        Attributes = ''
        # Optional string attributes
        AxesFormatX = "%.3g"
        # Number format for X-axis (in standard C form)
        AxesFormatY = "%.3g"
        # Number format for Y-axis (in standard C form)
        # ...
        # ...
    View = __View()

    @property
    def options(self):
        string = '\n// OPTIONS\n'
        for group in ['General', 'Print', 'Geometry', 'Mesh',
                      'Solver', 'PostProcessing', 'View']:
            string += self.__write_options(group)
        return string

    def __get_options(self, obj):
        options = [attr for attr in dir(obj)
                   if not callable(getattr(obj, attr))
                   and not attr.startswith("__")]
        return options

    def __write_options(self, group):
        string = ''
        opts = getattr(self, group)
        for opt in self.__get_options(opts):
            if opt == 'Color':
                colors = getattr(opts, 'Color')
                for cname in self.__get_options(colors):
                    cval = getattr(colors, cname)
                    cval = '{' + str(cval)[1:-1] + '}'
                    string += '%s.Color.%s = %s;\n' % (group, cname, cval)
            else:
                val = getattr(opts, opt)
                if isinstance(val, str):
                    val = '"' + str(val) + '"'
                val = str(val)
                string += '%s.%s = %s;\n' % (group, opt, val)
        return string


# Tests
if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
