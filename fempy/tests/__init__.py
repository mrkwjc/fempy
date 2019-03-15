# -*- coding: utf-8 -*-
import os
import subprocess

# Setup directories
testdir = os.path.dirname(str(__file__))
testdata = os.path.join(testdir, 'data/')
# Top level directory is a package directory
packagedir = os.path.split(testdir)[0]

# Setup pytest options
pytest_default_options = ['-v', '-rs',
                          '-W ignore::PendingDeprecationWarning']

# Setup environment
pathdir = os.path.split(packagedir)[0]
env = os.environ.copy()
curpath = env.get('PYTHONPATH', '')
env['PYTHONPATH'] = pathdir + ':' + curpath


def _collect_opts(opts, append_default_opts):
    opts = [] if opts is None else opts
    opts = opts.split() if isinstance(opts, str) else opts
    opts += pytest_default_options if append_default_opts else opts
    return opts


def gettestfile(module):
    """
    Search for test file for given module of the package and subpackages.
    Assumes that arrangement of tests mimics arrangement of modules in package.

    `module` can be a module type or an absolute path to the module file.

    Returns absolute path to test file or None (if test file does not exist).
    """
    if not isinstance(module, str):
        module = module.__file__  # if not filename then certainly module
    if module.endswith('.pyc'):
        module = module[:-1]  # we need .py file
    module = os.path.realpath(module)  # Need this?
    if testdir in module:  # this is probably test file to be used
        if os.path.split(module)[1].startswith('test_'):
            testfile = module
        else:
            testfile = ''
    elif testdir not in module and packagedir in module:
        module = module.replace(packagedir + os.path.sep, '')
        p, s = os.path.split(module)
        testfile = os.path.join(testdir, p, 'test_' + s)
    else:
        raise TypeError("Sorry, file '%s' is not related to package '%s'"
                        % (module, packagedir))
    return testfile if os.path.isfile(testfile) else None


def testmodule(module, opts=None, append_default_opts=True):
    """
    Run tests on module using subprocessed pytest call. If module name
    starts with test_ then then it is simply passed to pytest. If module
    is a regular python file, then test file is searched with `gettestfile`.

    If test file does not exist testing is skipped silently.
    """
    testfile = gettestfile(module)
    os.chdir(packagedir)  # run tests in package directory
    if testfile is not None:
        opts = _collect_opts(opts, append_default_opts)
        command = ['pytest'] + opts + [testfile]
        subprocess.call(command, env=env)


def testpackage(subpackage=None, opts=None, append_default_opts=True):
    """
    Run all tests for package.
    """
    os.chdir(packagedir)  # run tests in package directory
    subpackage = '' if subpackage is None else subpackage
    subpackage = subpackage.replace('.', '/')
    opts = _collect_opts(opts, append_default_opts)
    command = ['pytest'] + opts + [os.path.join(testdir, subpackage)]
    subprocess.call(command, env=env)
