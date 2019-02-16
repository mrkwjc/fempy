# -*- coding: utf-8 -*-

if __name__ == '__main__':
    import sys

    package = ''
    if len(sys.argv) > 1:
        package = sys.argv[1]
    # Run all tests
    try:
        from tests import testpackage  # try relative
    except ImportError:
        from fempy.tests import testpackage  # and then absolute
    testpackage(package,
                opts=[],
                append_default_opts=True)
