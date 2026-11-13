# -*- coding: utf-8 -*-
"""
Solver tests build their dummy models from random matrices. Some random
draws are badly conditioned for particular solvers (e.g. bicgstab breaks
down on Mbcs for ~10% of seeds), which made the tests flaky. Seed the
random generators before every test to make them reproducible.
"""
import numpy
import pytest
from fempy.backends import np

SEED = 0


@pytest.fixture(autouse=True)
def _seed_random():
    numpy.random.seed(SEED)
    if np.random is not numpy.random:  # cupy backend
        np.random.seed(SEED)
