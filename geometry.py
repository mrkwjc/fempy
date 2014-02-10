# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np
import networkx as nx
import pytest


class Primitive(object):
    tol = 1e-7

    def __repr__(self):
        return '%s: %s' % (self.__class__.__name__, self.groups)
        #return self.__str__()

    def eq(self, other):
        return self == other

    def ne(self, other):
        return not self.eq(other)


class Point(Primitive):
    def __init__(self, coors, groups=[], **kwargs):
        self.__dict__.update(kwargs)  # tol might be in kwargs
        coors = list(coors)
        if len(coors) == 0 or len(coors) > 3:
            raise ValueError('Wrong number of coordinates')
        if len(coors) == 1:
            coors += [0., 0.]
        if len(coors) == 2:
            coors += [0.]
        self.__coors = np.array(coors, dtype='float')
        self.groups = groups

    @property
    def coors(self):
        return self.__coors

    def eq(self, other):
        if type(self) == type(other):
            tol = min(self.tol, other.tol)
            return (abs(self.coors - other.coors) < tol).all()
        return False

    def distance(self, other):
        return np.linalg.norm(self.coors-other.coors)


class Curve(Primitive):
    def eq(self, other):
        if type(self) == type(other):
            sp = self.points
            op = other.points
            check = [p1.eq(p2) for p1, p2 in zip(sp, op)]
            if False not in check:
                return True
        return False

    def is_reversed(self, other):
        if type(self) == type(other):
            sp = self.points
            op = other.points[::-1]
            check = [p1.eq(p2) for p1, p2 in zip(sp, op)]
            if False not in check:
                return True
        return False


class Line(Curve):
    def __init__(self, start, end, groups=[], **kwargs):
        self.__dict__.update(kwargs)  # tol might be in kwargs
        assert start.ne(end)
        self.__start = start
        self.__end = end
        self.groups = groups

    @property
    def start(self):
        return self.__start

    @property
    def end(self):
        return self.__end

    @property
    def points(self):
        return [self.start, self.end]

    @property
    def coors(self):
        np.array([self.start.coors, self.end.coors])

    @property
    def length(self):
        return np.linalg.norm(self.start.coors-self.end.coors)


class CircularArc(Curve):
    def __init__(self, start, center, end, groups=[], **kwargs):
        self.__dict__.update(kwargs)  # tol might be in kwargs
        assert start.ne(center)
        assert start.ne(end)
        assert center.ne(end)
        radius1 = center.distance(start)
        radius2 = center.distance(end)
        chord = start.distance(end)
        assert abs(radius1 - radius2) <= self.tol  # cocircular?
        assert radius1 - chord/2. >= self.tol  # half circle?
        self.__start = start
        self.__center = center
        self.__end = end
        self.__plane = self.__get_plane()
        self.__midpoint = self.__get_midpoint()
        self.groups = groups

    @property
    def start(self):
        return self.__start

    @property
    def center(self):
        return self.__center

    @property
    def end(self):
        return self.__end

    @property
    def midpoint(self):
        return self.__midpoint

    @property
    def plane(self):
        return self.__plane

    @property
    def points(self):
        return [self.start, self.center, self.end]  # TODO - tuple

    @property
    def coors(self):
        np.array([self.start.coors, self.center.coors, self.end.coors])

    @property
    def radius(self):
        return self.center.distance(self.start)

    @property
    def chord(self):
        return self.start.distance(self.end)

    @property
    def angle(self):
        return 2 * np.arcsin((self.chord/2.)/self.radius)

    @property
    def length(self):
        return self.angle*self.radius

    def __get_plane(self):
        c = self.center.coors
        sc = self.start.coors - c
        ec = self.end.coors - c
        u = sc/np.linalg.norm(sc)
        n = np.cross(sc, ec)
        n = n/np.linalg.norm(n)
        v = np.cross(n, u)
        return u, v, n

    def __get_midpoint(self):
        c = self.center.coors
        r = self.radius
        a = self.angle
        u, v = self.plane[:-1]
        mcoors = r*np.cos(a/2.)*u + r*np.sin(a/2.)*v + c
        return Point(mcoors)


class Surface(Primitive):
    pass


class PlaneSurface(Surface):
    def __init__(self, curves, holes=[], groups=[], orientation=1, **kwargs):
        #curves, corient = self.__analyze_curves(curves, ort)
        self.__dict__.update(kwargs)  # tol might be in kwargs
        self.__graph, self.__curves, self.__corient = self.__arrange(curves)
        if not self.__coplanar_curves():
            raise ValueError("Curves are not coplanar")
        self.__holes = holes   # TODO: check if coplanar, check if inside
        self.groups = groups
        self.orientation = orientation  # see __setattr__
        # TODO: what about covering lines?

    @property
    def curves(self):
        return self.__curves

    @property
    def corient(self):
        return self.__corient

    @property
    def graph(self):
        return self.__graph

    @property
    def holes(self):
        return self.__holes

    @property
    def points(self):  # in current orientation order, no repetitions
        points = []
        for c, o in zip(self.curves, self.corient):
            if o == 1:
                pts = c.points
            else:
                pts = c.points[::-1]
            for p in pts:
                if p not in points:
                    points += [p]
        return points

    @property
    def coors(self):
        coors = []
        for p in self.points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def center(self):
        return self.coors.mean(axis=0)

    @property
    def polygon_points(self):  # only ends, repeated point at start and end
        points = []
        for c, o in zip(self.curves, self.corient):
            if o == 1:
                points += [c.start]
            else:
                points += [c.end]
        return points + [points[0]]

    @property
    def polygon_coors(self):
        coors = []
        for p in self.polygon_points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def polygon_center(self):
        return self.polygon_coors[:-1].mean(axis=0)

    def __arrange(self, curves):
        # Create graph
        g = nx.Graph()
        U = [c.start for c in curves]
        V = [c.end for c in curves]
        D = [{'curve': c} for c in curves]  # if curve is repeated, the last
        uvd = zip(U, V, D)
        ### HACK FOR CIRCLES AND ELLIPSES
        uvd2 = []
        for i, c in enumerate(curves):
            if hasattr(c, 'midpoint'):  # circle arc or ellipse arc or ...
                mp = c.midpoint
                uvd2 += [(c.start, mp, {'curve': c})]
                uvd2 += [(mp, c.end, {'curve': c})]
            else:
                uvd2 += [uvd[i]]
        uvd = uvd2
        ###
        g.add_edges_from(uvd)
        # Recreate graph with cycles only
        cycles = nx.cycle_basis(g)
        g = g.subgraph(sum(cycles, []))
        # Check if proper graph
        if len(cycles) == 0:
            raise ValueError('No line loops found')
        if len(cycles) > 1:
            for n, deg in g.degree().iteritems():
                if deg > 2:
                    raise ValueError("To many lines in point: %s" % n)
        # Make some efforts to get predictible order of curves
        for u, v, d in uvd:
            if u in g:
                root = u
                after_root = v
                break
        cycle = nx.cycle_basis(g, root=root)[0][::-1]  # only one cycle exists
        if cycle[-1] == after_root:
            cycle = [cycle[0]] + cycle[1:][::-1]  #
        # The above can be replaces by simple:
        #   cycle = nx.cycle_basis(g)[0][::-1]
        # but then we will get curves in random order
        # Now get list of curves and orientations
        circuit = cycle + [cycle[0]]
        curves = []
        corient = []
        for i in range(len(cycle)):
            u = circuit[i]
            v = circuit[i+1]
            c = g[u][v]['curve']
            if c not in curves:  # This 'if' is for circle hack
                curves += [c]
                if c.start == u:
                    corient += [1]
                else:
                    corient += [-1]
        return g, curves, corient

    def __coplanar_curves(self):
        # coors computed twice here
        rank = np.linalg.matrix_rank(self.coors - self.center, tol=self.tol)
        if rank == 2:
            return True
        return False

    def __get_orientation(self):
        vectors = self.polygon_coors - self.polygon_center
        lengths = np.sqrt((vectors**2).sum(1))
        slengths = lengths[0:-1] * lengths[1:]
        dots = (vectors[0:-1] * vectors[1:]).sum(1)
        cross = np.cross(vectors[0:-1], vectors[1:])
        angles = np.arccos(dots/slengths)
        signs = np.sign(cross.sum(1))  # cross.sum(1): dot product with [1,1,1]
        if (angles*signs).sum() < 0:  # is possible = 0 here?
            return -1  # clockwise
        return 1  # counter-clockwise

    def __setattr__(self, name, value):
        if name == 'orientation':
            if not hasattr(self, 'orientation'):
                current_orientation = self.__get_orientation()
            else:
                current_orientation = self.orientation

            if value not in [1, 'ccw', 'counterclockwise',
                             -1, 'cw', 'clockwise']:
                raise AttributeError('Wrong orientation name')

            curves = self.__curves
            corient = self.__corient
            c1 = value in [1, 'ccw', 'counterclockwise'] and \
                current_orientation in [-1, 'cw', 'clockwise']
            c2 = value in [-1, 'cw', 'clockwise'] and \
                current_orientation in [1, 'ccw', 'counterclockwise']
            if c1 or c2:
                    self.__curves = [curves[0]] + curves[1:][::-1]
                    self.__corient = [corient[0]] + corient[1:][::-1]
                    self.__corient = [-o for o in self.__corient]
        object.__setattr__(self, name, value)


class GMSHOptions(object):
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
        OCCFixDegenerated = 0
        # Fix degenerated edges/faces in STEP, IGES and BRep models
        OCCFixSmallEdges = 0
        # Fix small edges in STEP, IGES and BRep models
        OCCFixSmallFaces = 0
        # Fix small faces in STEP, IGES and BRep models
        OCCSewFaces = 0
        # Sew faces in STEP, IGES and BRep models
        OCCConnectFaces = 0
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
        Bunin = 0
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
        ColorCarousel = 1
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
        MultiplePassesMeshes = 0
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
        Optimize = 0
        # Optimize the mesh to improve the quality of tetrahedral elements
        OptimizeNetgen = 0
        # Optimize the mesh using Netgen to improve the quality of
        # tetrahedral elements
        Partitioner = 2
        # Partitioner software (1=Chacho, 2=METIS)
        Points = 0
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
        Remove4Triangles = 0
        # Try to remove nodes surrounded by 4 triangles in 2D triangular meshes
        ReverseAllNormals = 0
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
        SurfaceFaces = 0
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


import subprocess
import tempfile
import os


class GMSH(object):
    __eltypes = {1: (1, 'line2'),
                 2: (2, 'tria3'),
                 3: (2, 'quad4'),
                 4: (3, 'tetr4'),
                 5: (3, 'hexa8'),
                 6: (3, 'pris6'),
                 7: (3, 'pyra5'),
                 8: (1, 'line3'),
                 9: (2, 'tria6'),
                 10: (2, 'hexa9'),
                 11: (3, 'tetr10'),
                 12: (3, 'hexa27'),
                 13: (3, 'pris18'),
                 14: (3, 'pyra14'),
                 15: (0, 'point')}

    def __init__(self, geometry):
        self.__groups = {}
        self.geometry = geometry
        self.options = GMSHOptions()

    def domain(self):
        nodes, elements = self.__parse_msh()
        dims = {}
        etypes = {}
        egroups = {}
        ngroups = {}
        eentities = {}
        nentities = {}
        conec = {}
        for i, el in enumerate(elements):
            dim, etype = self.__eltypes[el.pop(0)]
            ntags = el.pop(0)
            egroup_number = el.pop(0) - 1
            try:
                group = self.__groups[dim][egroup_number]
            except:
                group = str(egroup_number)
            entity_number = el.pop(0) - 1
            entity = str(entity_number)  # TODO
            # skip other tags
            for j in range(ntags-2):
                el.pop(0)
            con = [n-1 for n in el]
            # Save things
            try:
                dims[dim] += [i]
            except KeyError:
                dims[dim] = [i]
                egroups[dim] = {}
                ngroups[dim] = {}
                eentities[dim] = {}
                nentities[dim] = {}
                etypes[dim] = {}
                conec[dim] = {}
            try:
                egroups[dim][group] += [i]
                ngroups[dim][group].update(con)
            except KeyError:
                egroups[dim][group] = [i]
                ngroups[dim][group] = set(con)
            try:
                eentities[dim][entity] += [i]
                nentities[dim][entity].update(con)
            except KeyError:
                eentities[dim][entity] = [i]
                nentities[dim][entity] = set(con)
            etypes[dim][i] = etype
            conec[dim][i] = np.asarray(con)

        # create domain
        from fempy.domain import Domain
        for dim in range(max(dims)+1):
            # if the only group in egroups is "0" then entities will serve
            # as groups, this is the case if Mesh.SaveAll option is set to 1
            if egroups[dim].keys() == ['0']:
                egroups[dim] = eentities[dim]
                ngroups[dim] = nentities[dim]
            # sort ngroups
            for key in ngroups[dim]:
                ngroups[dim][key] = sorted(ngroups[dim][key])

            # create domains
            if dim == 0:
                domain = None
            domain = Domain(nodes, conec[dim], etypes[dim],
                            egroups=egroups[dim], ngroups=ngroups[dim],
                            boundary = domain)
        return domain
            
        #nodes = np.asarray(nodes)
        #mesh = Mesh(nodes, conec, eltypes, eltags={}, ntags={})
        

    @property
    def geo(self):
        self.__groups.clear()
        g = self.geometry
        string = ''
        if isinstance(g, Point):
            string += self.__points([g])
            string += self.__physical_points([g])
        elif isinstance(g, (Line, CircularArc)):
            string += self.__points(g.points)
            string += self.__curves(g.points, [g])
            string += self.__physical_points(g.points)
            string += self.__physical_curves([g])
        elif isinstance(g, (PlaneSurface,)):
            string += self.__points(g.points)
            string += self.__curves(g.points, g.curves)
            string += self.__surfaces(g.curves, [g])
            string += self.__physical_points(g.points)
            string += self.__physical_curves(g.curves)
            string += self.__physical_surfaces([g])
        #elif isinstance(g, (Volume,)):
        #    pass
        else:
            raise TypeError('Unknown geometry type')
        string += self.options.options
        return string

    @property
    def msh(self):
        gfn = self.__write_tempfile(self.geo)
        mfn = gfn+'.msh'
        out = subprocess.check_output(['gmsh', '-3', gfn],
                                      stderr=subprocess.STDOUT)
        print out  # parse!
        mfn_file = open(mfn, 'r')
        m = mfn_file.read()
        mfn_file.close()
        os.remove(gfn)
        os.remove(mfn)
        return m

    def remesh(self): pass

    def preview(self, default='mesh'):
        if default == 'mesh':
            fn = self.__write_tempfile(self.msh)
        elif default == 'geo':
            fn = self.__write_tempfile(self.geo)
        else:
            pass
        out = subprocess.call(['gmsh', fn], stderr=subprocess.STDOUT)
        os.remove(fn)
        return out

    def __write_tempfile(self, txt):
        f = tempfile.NamedTemporaryFile(delete=False)
        f.write(txt)
        name = f.name
        f.close()
        return name

    def __parse_msh(self):
        msh = self.msh.split('\n')
        msh.reverse()
        line = msh.pop()
        while(line != '$Nodes'):        # Read until we find the nodes
            line = msh.pop()
        msh.pop()                       # Skip next line (number of nodes)
        nodes = []
        line = msh.pop()
        while(line != '$EndNodes'):     # Read nodes
            nodes += [map(float, line.split()[1:])]
            line = msh.pop()
        while(line != '$Elements'):     # Read until we find elements
            line = msh.pop()
        msh.pop()                       # Skip next line (number of elements)
        elements = []
        line = msh.pop()
        while(line != '$EndElements'):  # Read elements
            elements += [map(int, line.split()[1:])]
            line = msh.pop()
        return nodes, elements

    def __points(self, points):
        string = ''
        for i, point in enumerate(points):
            coors = point.coors.tolist().__str__()[1:-1]
            if not hasattr(point, 'elsize'):
                string += 'Point(%i) = {%s};\n' % (i+1, coors)
            else:
                elsize = point.elsize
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
        for i, curve in enumerate(curves):
            if type(curve) == Line:
                start = points.index(curve.start) + 1
                end = points.index(curve.end) + 1
                string += 'Line(%i) = {%i, %i};\n' % (i+1, start, end)
            elif type(curve) == CircularArc:
                start = points.index(curve.start) + 1
                center = points.index(curve.center) + 1
                end = points.index(curve.end) + 1
                string += 'Circle(%i) = {%i, %i, %i};\n' \
                          % (i+1, start, center, end)
            else:
                raise TypeError('Unknown curve type')
        return string

    def __physical_curves(self, curves):
        groups = []
        curves = self.geometry.curves
        towrite = {}
        for i, curve in enumerate(curves):
            for group in curve.groups:
                if group not in groups:
                    groups += [group]
                    ip = len(groups)
                    towrite[ip] = [i+1]
                else:
                    ip = groups.index(group) + 1
                    towrite[ip] += [i+1]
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
            loops = [(surface.curves, surface.corient)]
            loops += [(h.curves, h.corient) for h in surface.holes]
            llst = []
            for loop in loops:
                if loop not in curve_loops:
                    curve_loops += [loop]
                    icl = len(curve_loops)
                else:
                    icl = curve_loops.index(loop) + 1
                clst = [(curves.index(c)+1)*o for c, o in zip(*loop)]
                cstr = str(clst)[1:-1]
                lstring += 'Line Loop(%i) = {%s};\n' % (icl, cstr)
                llst += [icl]
            lstr = str(llst)[1:-1]
            if type(surface) == PlaneSurface:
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

#### MESH
class ArrayWithGroups(np.ndarray):  # Array with groups
    def __new__(cls, coors, groups={}):
        obj = np.asarray(coors).view(cls)
        obj.groups = groups
        return obj

    def __array_finalize__(self, obj):
        if obj is None: return
        self.groups = getattr(obj, 'groups', None)

    def __getitem__(self, key):
        if key in self.groups.keys():
            key = self.groups[key]
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
    
class Coors(object):
    def __init__(self, coors, groups = {}, entities={}, tol=1e-7):
        # Analyze coors to get dimension
        original_coors = np.asarray(coors)  # nodes supposed to be 3D always?
        unique0 = (abs(coors[:, 0] - coors[0, 0]) < tol).all()
        unique1 = (abs(coors[:, 1] - coors[0, 1]) < tol).all()
        unique2 = (abs(coors[:, 2] - coors[0, 2]) < tol).all()
        if not unique0 and not unique1 and not unique2:
            ndime = 3
            coors = original_coors
        elif unique0 and not unique1 and not unique2:
            ndime = 2
            coors = original_coors[:, [1, 2]]
        elif not unique0 and unique1 and not unique2:
            ndime = 2
            coors = original_coors[:, [0, 2]]
        elif not unique0 and not unique1 and unique2:
            ndime = 2
            coors = original_coors[:, [0, 1]]
        elif unique0 and unique1 and not unique2:
            ndime = 1
            coors = original_coors[:, [2]]
        elif unique0 and not unique1 and unique2:
            ndime = 1
            coors = original_coors[:, [1]]
        elif not unique0 and unique1 and unique2:
            ndime = 1
            coors = original_coors[:, [0]]
        else:
            raise ValueError("Single point in nodes")
        self.ndime = ndime
        self.groups = groups
        self.entities = entities
        self.tol = tol
        self.__original_coors = original_coors
        self.__coors = coors

    def __getitem__(self, key):
        if key in self.groups.keys():
            key = self.groups[key]
        return self.__coors[key]

    def by_group(self, key):
        key = self.groups[key]
        return self.__coors[key]

    def by_entity(self, key):
        key = self.entities[key]
        return self.__coors[key]


class Conec(object):
    def __init__(self, conec, eltypes, groups={}, entities={}):
        assert len(conec) == len(eltypes)
        self.__conec = conec
        self.__eltypes = eltypes
        self.groups = groups
        self.entities = entities
        elems = {}
        for i, e in enumerate(eltypes):
            try:
                elems[e] += [i]
            except:
                elems[e] = [i]
        self.elems = elems

    def __getitem__(self, key):  # by group by default
        if key in self.groups.keys():
            key = self.groups[key]
            return [(self.__eltypes[k], self.__conec[k]) for k in key]
        else:
            return self.__conec[key]

    def by_group(self, key):
        key = self.groups[key]
        return [(self.__eltypes[k], self.__conec[k]) for k in key]

    def by_entity(self, key):
        key = self.entities[key]
        return [(self.__eltypes[k], self.__conec[k]) for k in key]

    def by_elem(self, key):
        key = self.elems[key]
        return [(self.__eltypes[k], self.__conec[k]) for k in key]


class Domain(object):
    def __init__(self, coors, conec, groups={}, boundary=None, tol=1e-7):
        self.__original_coors = np.asarray(coors)
        self.__conec = conec
        self.groups = groups
        if boundary is not None:
            assert (coors == boundary.coors).all()
        self.boundary = boundary
        self.tol = tol
        self.__coors, self.ndime = self.__get_dim()
        self.__eltypes = self.__create_elems()

    def __create_elems(self):
        conec = self.__conec        
        eltypes = set()
        for i, con in conec.iteritems():
            #eltypes con[0]
            if elname in ['point', 'Point1n', 15]:
                from fempy.elems import Point1n
                elinst = Point1n()
            if elname in ['lin2', 'line2', 'Line2n1g', 1]:
                from fempy.elems import Line2n1g
                elinst = Line2n1g()
            if elname in ['lin3', 'line3', 'Line3n2g', 8]:
                from fempy.elems import Line3n2g
                elinst = Line3n2g()
            elif elname in ['tri3', 'tria3', 'Tria3n1g', 2]:
                from fempy.elems import Tria3n1g
                elinst = Tria3n1g()
            elif elname in ['tri6', 'tria6', 'Tria6n3g', 9]:
                from fempy.elems import Tria6n3g
                elinst = Tria6n3g()
            elif elname in ['tet4', 'tetr4', 'Tetr4n1g', 4]:
                from fempy.elems import Tetr4n1g
                elinst = Tetr4n1g()
            elif elname in ['tet10', 'tetr10', 'Tetr10n4g', 11]:
                from fempy.elems import Tetr10n4g
                elinst = Tetr10n4g()
            else:
                raise TypeError('Not supported element "%s" in %iD space'
                                % (elname, self.ndime))
            self.eltypes[elname] = elinst

    def __get_dim(self):
        # Analyze coors to get dimension
        original_coors = np.asarray(coors)  # nodes supposed to be 3D always?
        unique0 = (abs(coors[:, 0] - coors[0, 0]) < tol).all()
        unique1 = (abs(coors[:, 1] - coors[0, 1]) < tol).all()
        unique2 = (abs(coors[:, 2] - coors[0, 2]) < tol).all()
        if not unique0 and not unique1 and not unique2:
            ndime = 3
            coors = original_coors
        elif unique0 and not unique1 and not unique2:
            ndime = 2
            coors = original_coors[:, [1, 2]]
        elif not unique0 and unique1 and not unique2:
            ndime = 2
            coors = original_coors[:, [0, 2]]
        elif not unique0 and not unique1 and unique2:
            ndime = 2
            coors = original_coors[:, [0, 1]]
        elif unique0 and unique1 and not unique2:
            ndime = 1
            coors = original_coors[:, [2]]
        elif unique0 and not unique1 and unique2:
            ndime = 1
            coors = original_coors[:, [1]]
        elif not unique0 and unique1 and unique2:
            ndime = 1
            coors = original_coors[:, [0]]
        else:
            raise ValueError("Single point in nodes")
        self.ndime = ndime
        self.groups = groups
        self.entities = entities
        self.tol = tol
        self.__original_coors = original_coors
        self.__coors = coors

    def __call__(self, group=None):
        for elname, conec in self.conec:
            elem = self.eltypes[elname].init(self.coors[conec])
            yield elem



####################### Tests
class TestPrimitivies:
    # Points
    A = Point([0, 0, 0], elsize=0.2, groups=['A', 'corners'])
    B = Point([1, 0, 0], elsize=0.1, groups=['B', 'corners'])
    C = Point([0, 1, 0], elsize=0.1, groups=['C', 'corners'])
    D = Point([0, -1e-8, 0], elsize=0.5, groups=['D', 'corners'])
    E = Point([2, 0, 0], elsize=0.5, groups=['E'])
    F = Point([1+np.sqrt(2), 0, 0], elsize=0.5, groups=['F'])
    G = Point([0.5, 0.5, 0], elsize=0.2, groups=['G', 'corners'])
    H = Point([0.25, 0.25, 0], elsize=0.2, groups=['H', 'corners'])
    I = Point([0, 0, 1e-6], groups=['I', 'corners'])  # out of plane
    J = Point([0, 0, 1], groups=['J', 'corners'])  # out of plane
    K = Point([0.0001, 0.9999, 0], groups=['K', 'corners'])
    L = Point([-2., 0, 0], groups=['L'])

#               C
#              o
#              |\
#              | \
#              |  \
#              |   o G
#              | H  \
#              |  o  \
#    o_________o______o______o___o
#    L         A,D    B      E   F

    # Lines
    AB = Line(A, B, groups=['AB', 'boundary'])
    BC = Line(B, C, groups=['BC', 'boundary'])
    CA = Line(C, A, groups=['CA', 'boundary'])

    BD = Line(B, D, groups=['BD', 'boundary'])
    DC = Line(D, C, groups=['DC', 'boundary'])
    CD = Line(C, D, groups=['CD', 'boundary'])
    AC = Line(A, C, groups=['AC', 'boundary'])
    CB = Line(C, B, groups=['CB', 'boundary'])
    AE = Line(A, E, groups=['AE', 'boundary'])
    BE = Line(B, E, groups=['BE', 'boundary'])
    CE = Line(C, E, groups=['CE', 'boundary'])
    CF = Line(C, F, groups=['CF', 'boundary'])
    CJ = Line(C, J, groups=['CJ'])
    JB = Line(J, B, groups=['JB'])
    AJ = Line(A, J, groups=['AJ'])
    AH = Line(A, H, groups=['AH'])
    HB = Line(H, B, groups=['HB'])
    AK = Line(A, K, groups=['AK'])
    KB = Line(K, B, groups=['KB'])
    IH = Line(I, H, groups=['IH'])
    IC = Line(I, C, groups=['IC'])
    AL = Line(A, L, groups=['AL'])
    LC = Line(L, C, groups=['LC'])

    # Circular Arcs
    BAC = CircularArc(B, A, C, groups=['BAC'])
    BDC = CircularArc(B, D, C, groups=['BDC'])
    CAB = CircularArc(C, A, B, groups=['CAB'])
    CDB = CircularArc(C, D, B, groups=['CDB'])
    FBC = CircularArc(F, B, C, groups=['FBC'])
    BCJ = CircularArc(B, C, J, groups=['BCJ'])
    # Plane surfaces
#    ABC = PlaneSurface([AB, BC, CA], groups=['domain'])


class TestPoint(TestPrimitivies):
    def test_eq_ne(self):
        assert self.A != self.D
        assert self.A.eq(self.D)
        assert self.A.ne(self.B)

        class Pseudo:
            coors = np.array([0, 0, 0])
        P = Pseudo()
        assert not self.A.eq(P)


class TestLine(TestPrimitivies):
    def test_degenerated_line(self):
        with pytest.raises(AssertionError):
            Line(self.D, self.A)
        with pytest.raises(AssertionError):
            Line(self.A, self.D)

    def test_eq_ne(self):
        assert self.DC.eq(self.AC)
        assert self.DC.ne(self.AB)

    def test_is_reversed(self):
        assert self.DC.is_reversed(self.CD)
        assert self.DC.is_reversed(self.CA)

    def test_length(self):
        np.testing.assert_almost_equal(self.BC.length, np.sqrt(2))


class TestCircularArc(TestPrimitivies):
    def test_degenerated_arc(self):
        with pytest.raises(AssertionError):
            CircularArc(self.D, self.B, self.E)  # 180 degree
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.C, self.B)  # not co-circular
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.D, self.B)  # start eq center
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.B, self.D)  # start eq end
        with pytest.raises(AssertionError):
            CircularArc(self.B, self.A, self.D)  # center eq end

    def test_eq_ne(self):
        assert self.BAC.eq(self.BDC)
        assert self.BAC.ne(self.FBC)

    def test_is_reversed(self):
        assert self.BAC.is_reversed(self.CDB)

    def test_radius(self):
        assert round(self.BAC.radius - 1., 7) == 0
        assert round(self.FBC.radius - np.sqrt(2), 7) == 0

    def test_angle(self):
        assert round(self.BAC.angle - np.pi/2., 7) == 0

    def test_chord(self):
        assert round(self.BAC.chord - np.sqrt(2), 7) == 0

    def test_length(self):
        assert round(self.BAC.length - 1*np.pi/2., 7) == 0

    def test_midpoint(self):
        target = np.array([0.57735027, -0.15470054,  0.57735027])
        check = abs(self.BCJ.midpoint.coors - target) < 1e-7
        assert check.all() is True


class TestPlaneSurface(TestPrimitivies):
    def test_proper_definition(self):
        ABC = PlaneSurface([self.AB, self.BC, self.CA])
        assert ABC.curves == [self.AB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1]

    def test_repeating_lines(self):
        ABC = PlaneSurface([self.AB, self.BC, self.CA, self.CD, self.CA])
        assert ABC.curves == [self.AB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1]

    def test_not_connected_lines(self):
        ABC = PlaneSurface([self.AB, self.BC, self.CA, self.BE])
        assert ABC.curves == [self.AB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1]

    def test_overconnected_lines(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.AB, self.BC, self.CA, self.BE, self.CE])

    def test_reorient_single_curve(self):
        ABC = PlaneSurface([self.AB, self.CB, self.CA])
        assert ABC.curves == [self.AB, self.CB, self.CA]
        assert ABC.corient == [1, -1, 1]

    def test_reorganize_curves(self):
        ABC = PlaneSurface([self.AB, self.CE, self.BE, self.AC])
        assert ABC.curves == [self.AB, self.BE, self.CE, self.AC]
        assert ABC.corient == [1, 1, -1, -1]

    def test_reorient_curve_loop(self):
        ABC = PlaneSurface([self.AB, self.CE, self.BE, self.AC],
                           orientation=-1)
        assert ABC.curves == [self.AB, self.AC, self.CE, self.BE]
        assert ABC.corient == [-1, 1, 1, -1]

    def test_cw_ccw_xy(self):
        ABC = PlaneSurface([self.DC, self.BD, self.BC], orientation='cw')
        assert ABC._PlaneSurface__get_orientation() == -1
        assert ABC.curves == [self.DC, self.BC, self.BD]
        assert ABC.corient == [1, -1, 1]
        ABC.orientation = 'counterclockwise'
        assert ABC.curves == [self.DC, self.BD, self.BC]
        assert ABC.corient == [-1, -1, 1]

    def test_cw_ccw_xz(self):
        ABC = PlaneSurface([self.JB, self.AB, self.AJ])
        assert ABC._PlaneSurface__get_orientation() == 1
        assert ABC.curves == [self.JB, self.AB, self.AJ]
        assert ABC.corient == [1, -1, 1]
        ABC.orientation = 'counterclockwise'
        assert ABC.curves == [self.JB, self.AB, self.AJ]
        assert ABC.corient == [1, -1, 1]

    def test_cw_ccw_yz(self):
        ABC = PlaneSurface([self.CA, self.CJ, self.AJ], orientation=-1)
        assert ABC._PlaneSurface__get_orientation() == -1
        assert ABC.curves == [self.CA, self.AJ, self.CJ]
        assert ABC.corient == [1, 1, -1]
        ABC.orientation = 'ccw'
        assert ABC.curves == [self.CA, self.CJ, self.AJ]
        assert ABC.corient == [-1, 1, -1]

    def test_cw_ccw_xyz(self):
        ABC = PlaneSurface([self.BC, self.CJ, self.JB])
        assert ABC._PlaneSurface__get_orientation() == 1
        assert ABC.curves == [self.BC, self.CJ, self.JB]
        assert ABC.corient == [1, 1, 1]
        ABC.orientation = 'cw'
        assert ABC.curves == [self.BC, self.JB, self.CJ]
        assert ABC.corient == [-1, -1, -1]

    def test_cw_ccw_negative(self):
        ABC = PlaneSurface([self.AL, self.LC, self.CA], orientation=-1)
        assert ABC._PlaneSurface__get_orientation() == -1
        ABC = PlaneSurface([self.AC, self.AL, self.LC])
        assert ABC._PlaneSurface__get_orientation() == 1

    def test_cw_ccw_concave(self):
        ABC = PlaneSurface([self.AH, self.HB, self.BC, self.CA])
        assert ABC.curves == [self.AH, self.HB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1, 1]

    def test_cw_ccw_very_concave(self):
        ABC = PlaneSurface([self.AK, self.KB, self.BC, self.CA],
                           orientation=-1)
        assert ABC.curves == [self.AK, self.CA, self.BC, self.KB]
        assert ABC.corient == [-1, -1, -1, -1]

    def test_non_coplanar(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.AH, self.HB, self.JB, self.AJ])

    def test_almost_coplanar(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.IH, self.HB, self.BC, self.IC])
        PlaneSurface([self.IH, self.HB, self.BC, self.IC], tol=1e-6)

    def test_non_coplanar_arc(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.BAC, self.CJ, self.JB])

    def test_no_curve_loops(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.BAC, self.CJ, self.AB, self.HB])

    def test_two_curves(self):
        ABC = PlaneSurface([self.BAC, self.BC])
        assert ABC.curves == [self.BAC, self.BC]
        assert ABC.corient == [1, -1]
        ABC = PlaneSurface([self.BC, self.BAC])
        assert ABC.curves == [self.BC, self.BAC]
        assert ABC.corient == [1, -1]

    def test_colinear_lines(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.AB, self.BE, self.AE])


if __name__ == '__main__':
#    pytest.main(str(__file__))  # Run tests from current file

    A = Point([0, 0, 0], elsize=0.1, groups=['A', 'corners'])
    B = Point([1, 0, 0], elsize=0.2, groups=['B', 'corners'])
    C = Point([0, 1, 0], elsize=0.5, groups=['C', 'corners'])
    L = Point([-2., 0, 0], groups=['L'])
    F = Point([1+np.sqrt(2), 0, 0], elsize=0.5, groups=['F'])
    J = Point([0, 0, 1], groups=['J', 'corners'])  # out of plane

    AB = Line(A, B, groups=['AB', 'boundary'])
    BC = Line(B, C, groups=['BC', 'boundary'])
    CA = Line(C, A, groups=['CA', 'boundary'])
    AC = Line(A, C, groups=['AC', 'boundary'])
    AL = Line(A, L, groups=['AL'])
    LC = Line(L, C, groups=['LC'])
    BCJ = CircularArc(B, C, J)
    FBC = CircularArc(F, B, C)
    CBF = CircularArc(F, B, C)

#    ABC = PlaneSurface([AL, LC, CA])
    #ABC.preview()

    def circle2D(r=1.0, center=(0, 0), **kwargs):
        # kwargs are passed to curves
        xc, yc = center
        O = Point(center)
        A = Point((xc+r, yc), groups=['A'])
        B = Point((xc, yc+r), groups=['B'])
        C = Point((xc-r, yc), groups=['C'])
        D = Point((xc, yc-r), groups=['D'])
        AOB = CircularArc(A, O, B, groups=['AB', 'boundary'])
        BOC = CircularArc(B, O, C, groups=['BC', 'boundary'])
        COD = CircularArc(C, O, D, groups=['CD', 'boundary'])
        DOA = CircularArc(D, O, A, groups=['DA', 'boundary'])
        #BO = Line(B, O, ['BO'])
        #OA = Line(O, A, ['OA'])

        AOA = PlaneSurface([AOB, BOC, COD, DOA], groups=['domain'])
        #AOB = PlaneSurface([AOB, BO, OA])
        return AOA

    AOA = circle2D()
#    AOA.mesh.options
#    AOA.mesh.create()
    #for be in AOA.curves["AOB"].mesh.elems"
#    for e in domain.elems: pass
#    for be in domain.boundary.elems: pass
#    domain = AOA.mesh()
    gmsh = GMSH(AOA)
#    AOA.geo()
    #domain = gmsh.domain
    #for e in domain.boundary(AOB): pass

    #print domain.elems.groups
#    u = ContinuousVectorField(domain)
#    f = ContinuousVectorField(domain)
#    
#    solve(u, f)

#    ABC = PlaneSurface([AB, BC, CA], groups=['ABC'])
#    ABC = PlaneSurface([AC, BC, AB], groups=['ABC'])


#    g = Geometry()
#    g.add_surface(ABC)
#    g.dump_gmsh_geo_file('trial.geo')
