---------------
Getting started
---------------

Requirements
^^^^^^^^^^^^
You will need Python-2.7 and recent versions of numpy, scipy, matplotlib and ETS (Enthought Tool Suite) packages. On Windows you can install `Python(x,y) <https://code.google.com/p/pythonxy/>`_ bundle to get everything at once. Moreover you will need `Gmsh <geuz.org/gmsh/‎>`_ for meshing purposes.

Short instructions
^^^^^^^^^^^^^^^^^^
Install all requirements, then checkout fempy code from the subversion repository:

    ``svn co http://geotech.p.lodz.pl:5080/svn/fempy/trunk fempy``

Add fempy parent directory to PYTHONPATH and play with examples. Remember that you still have to have gmsh executable in your PATH.

Step-by-step instructions for Windows users
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
1. Download and install `Python(x,y) <https://code.google.com/p/pythonxy/wiki/Downloads>`_. Use Full installation type.
#. Download `Gmsh <http://geuz.org/gmsh/#Download>`_, unpack it and copy gmsh executable to C:\\Python27 (which is in your PATH).
#. Download and install `TortoiseSVN <http://tortoisesvn.net/downloads.html>`_.
#. Create somewhere folder `projects` and inside it folder `fempy`.
#. Right click on `fempy` folder and choose "SVN Checkout...".
#. In the repository field enter ``http://geotech.p.lodz.pl:5080/svn/fempy/trunk`` and click OK. The package should be downloaded.
#. Run ``Python(x,y)`` from desktop shortcut, then run ``Spyder`` application (this can take a while for the first time).
#. Make basic (but important!) configurations of ``Spyder``:
    a. Open menu Tools->PYTHONPATH manager, then add `projects` (!) folder to the list and press Synchronize,
    #. In the upper right corner of the ``Spyder`` window change working directory to `projects` folder,
    #. Open menu Tools->Preferences->Editor->Code Introspection/Analysis, then in the field Analysis check "Style analysis (pep8)",
    #. Open menu Tools->Preferences->Console->External modules, then in the field PyQt choose "API #2",
    #. Open menu Tools->Preferences->Ipython console->Graphics, then in the field Graphics backend choose "Automatic",
    #. Open menu Tools->Preferences->Ipython console->Startup, then choose "Open an IPython console at startup".
#. Re-run ``Spyder`` to save new settings.
#. Open one of the ``fempy`` examples and run it by pressing F5. Choose the default settings in the window, which will appear.
#. If you would like to edit examples it is good idea to copy them first to another location.

Warning :)
^^^^^^^^^^
``fempy`` is at the pre-alpha development. EVERYTHING in the package can change and your "production" scripts are very likely to not work with future ``fempy`` revisions. You should feel like a developer rather then software user.
