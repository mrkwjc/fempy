# -*- coding: utf-8 -*-

if __name__ == '__main__':
    # Run all tests
    try:
        from tests import testpackage  # try relative
    except ImportError:
        from fempy.tests import testpackage  # and then absolute
    testpackage('',
                opts=[],
                append_default_opts=True)
