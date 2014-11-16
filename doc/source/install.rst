------------
Installation
------------

Requirements
^^^^^^^^^^^^
You will need Python-2.7 and recent versions of numpy, scipy, matplotlib and ETS (Enthought Tool Suite) packages. On Windows you can install `Python(x,y) <https://code.google.com/p/pythonxy/>`_ to get everything at once. Moreover you will need `Gmsh <geuz.org/gmsh/‎>`_ for meshing purposes.

Short installation instructions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Install all requirements, then checkout fempy code from the subversion repository:

    ``svn co http://geotech.p.lodz.pl:5080/svn/fempy/trunk fempy``

Use login: `guest` and password: `guest`. Add fempy parent directory to PYTHONPATH and play with examples. Remember that you still have to have gmsh executable in your PATH.

Step-by-step installation instructions for Windows users
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
1. Download and install `Python(x,y) <https://code.google.com/p/pythonxy/wiki/Downloads>`_. Use Full installation type.
#. Download `Gmsh <http://geuz.org/gmsh/#Download>`_, unpack it and copy gmsh executable to C:\\Python27 (which is in your PATH).
#. Download and install `TortoiseSVN <http://tortoisesvn.net/downloads.html>`_.
#. Create somewhere folder `projects` and inside it folder `fempy`.
#. Right click on `fempy` folder and choose "SVN Checkout...".
#. In the "URL of repository" field enter ``http://geotech.p.lodz.pl:5080/svn/fempy/trunk`` and click OK. Use login: `guest` and password: `guest`. The package should be downloaded.
#. Run ``Python(x,y)`` from desktop shortcut, then run ``Spyder`` application (this can take a while for the first time).
#. Make basic (but important!) configurations of ``Spyder``:
    a. Open menu Tools->PYTHONPATH manager, then add `projects` (!) folder to the list and press Synchronize,
    #. In the upper right corner of the ``Spyder`` window change working directory to `projects` folder,
    #. Open menu Tools->Preferences->Editor->Code Introspection/Analysis, then in the field Analysis check "Style analysis (pep8)",
    #. Open menu Tools->Preferences->Console->External modules, then in the field PyQt choose "API #2",
    #. Open menu Tools->Preferences->Ipython console->Graphics, then in the field Graphics backend choose "Automatic",
    #. Open menu Tools->Preferences->Ipython console->Startup, then choose "Open an IPython console at startup".
#. Re-run ``Spyder`` to save new settings.
#. Open in ``Spyder`` one of the ``fempy`` examples and run it by pressing F5. Choose the default settings in the window, which will appear.
#. If you would like to edit examples it is good idea to copy them first to another location.

.. Notes on meshing
.. ^^^^^^^^^^^^^^^^
.. The intended mesh creation in ``fempy`` follows::
.. 
..     # Creates rectanglular mesh
..     from fempy.meshes import GeoData
..     from fempy.meshes import GmshMesher
.. 
..     x0, y0 = 0.0, 0.0
..     a,  b  = 1.0, 1.0
..     
..     g = GeoData()
..     
..     g.addPoint([x0,   y0],   ID=0)
..     g.addPoint([x0+a, y0],   ID=1)
..     g.addPoint([x0+a, y0+b], ID=2)
..     g.addPoint([x0,   y0+b], ID=3)
.. 
..     g.addSpline([0, 1], ID=0, marker='bottom')
..     g.addSpline([1, 2], ID=1, marker='right')
..     g.addSpline([2, 3], ID=2, marker='top')
..     g.addSpline([3, 0], ID=3, marker='left')
.. 
..     loop = [0, 1, 2, 3]
.. 
..     g.addSurface(loop, ID=0, marker='domain')
..   
..     m = GmshMesher(geoData=g, elSizeFactor=0.05, elType='tri3')
..     
.. However you can use also ``gmsh`` graphical interface to create meshes. Then import the mesh with::
.. 
..     from fempy.meshes import GmshMesher
..     m = GmshMesher('path to gmsh .geo file', elSizeFactor=0.05, elType='tri3')
.. 
.. or::
.. 
..     from fempy.meshes import GmshMesher
..     m = GmshMesher('path to gmsh .msh file')
.. 
.. .. note::
.. 	Code for meshing is currently heavily based on ``pycalfem`` code. See examples in pycalfem directory...
.. 
