# -*- coding: utf-8 -*-
from fempy.testing import testdir


if __name__ == '__main__':
    import pytest
    import sys
    import os

    if len(sys.argv) > 1:
        testdir = os.path.join(testdir, sys.argv[1])
    pytest.main([testdir, '-v'])  # Run tests from current directory
