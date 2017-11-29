# -*- coding: utf-8 -*-
from fempy.testing import testdir


if __name__ == '__main__':
    import pytest
    pytest.main([testdir, '-v'])  # Run tests from current directory
