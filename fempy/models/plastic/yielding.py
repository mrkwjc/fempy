# -*- coding: utf-8 -*-
"""
Created on Fri Nov 28 13:46:53 2014

@author: mwojc
"""
import numpy as np
from fempy.fields.algebra import TensorCalc, dot
from fempy.domain.tools import cached_property, invalidate_caches


class YieldFunction(object):
    pass


class DruckerPrager(YieldFunction):
    def __init__(self, phi, c=1., b0=0.5):
        self.phi = phi
        self.c = c
        self.b0 = b0

    @property
    def sigma(self):
        if not hasattr(self, '_sigma'):
            self._sigma = TensorCalc()
        return self._sigma  # .tensor

    @sigma.setter
    def sigma(self, s):
        if not hasattr(self, '_sigma'):
            self._sigma = TensorCalc()
        self._sigma.tensor = s

    @property
    def phi(self):
        if not hasattr(self, '_phi'):
            self._phi = None
        return self._phi

    @phi.setter
    def phi(self, phi):
        self._phi = phi
        invalidate_caches(self)

    @property
    def c(self):
        if not hasattr(self, '_c'):
            self._c is None
        return self._c

    @c.setter
    def c(self, c):
        self._c = c
        invalidate_caches(self)

    @property
    def b0(self):
        if not hasattr(self, '_b0'):
            self._b0 is None
        return self._b0

    @b0.setter
    def b0(self, b0):
        self._b0 = b0
        invalidate_caches(self)

    @cached_property
    def sinphi(self):
        return np.sin(np.deg2rad(self.phi))

    @cached_property
    def cosphi(self):
        return np.cos(np.deg2rad(self.phi))

    @cached_property
    def A(self):
        s = self.sinphi
        b = self.b0
        return 2. * np.sqrt((b**2 - b + 1)/3.) / (3. + s - 2*b*s)

    @cached_property
    def alpha(self):
        return self.A * self.sinphi

    @cached_property
    def k(self):
        return 3. * self.A * self.c * self.cosphi

    def f(self, sigma=None):
        if sigma is not None:
            self.sigma = sigma
        I1 = self.sigma.I1
        sqrtJ2 = self.sigma.sqrtJ2
        alpha = self.alpha
        k = self.k
        #
        return sqrtJ2 + alpha*I1 - k

    def df(self, sigma=None):
        if sigma is not None:
            self.sigma = sigma
        dev = self.sigma.dev
        sqrtJ2 = self.sigma.sqrtJ2
        n = self.sigma.shape[0]
        alpha = self.alpha
        #
        df = dot(dev, 0.5/sqrtJ2)
        for i in range(n):
            df[..., i, i] += alpha  # TODO: wait for proper np.diagonal
        return df


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
