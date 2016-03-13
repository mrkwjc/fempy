# -*- coding: utf-8 -*-
"""
Created on Fri Nov 28 13:46:53 2014

@author: mwojc
"""
import numpy as np
from fempy.fields.operators import i1, i2, meandev
from fempy.fields.algebra import dot


class YieldFunction(object):
    pass


class DruckerPrager(YieldFunction):
    def __init__(self, phi, c=1., mc='compression_fit'):
        self.phi = phi
        self.c = c
        self.mc = mc

    def f(self, sigma, df=False):
        mean, deviator = meandev(sigma)
        I1 = i1(sigma)
        J2 = -i2(deviator)

        phi = np.deg2rad(self.phi)
        c = self.c
        sn = np.sin(phi)
        cs = np.cos(phi)
        sqrt3 = np.sqrt(3.)
        if self.mc in [0, 'compression_fit']:
            alpha = 2*sn/(sqrt3*(3-sn))
            k = 6*c*cs/(sqrt3*(3-sn))
        elif self.mc in [1, 'extension_fit']:
            alpha = 2*sn/(sqrt3*(3+sn))
            k = 6*c*cs/(sqrt3*(3+sn))
        elif self.mc in [2, 'inscribe']:
            alpha = sn/(sqrt3*(np.sqrt(3+sn**2)))
            k = 3*c*cs/(sqrt3*(np.sqrt(3+sn**2)))
        else:
            raise TypeError("No such M-C fit: %s" % self.mc)
        sqrtJ2 = np.sqrt(J2)
        f = sqrtJ2 + alpha*I1 - k
        # mask = f > 0  # yielding
        if not df:
            return f
        else:
            df = dot(deviator, 0.5/sqrtJ2)
            n = sigma.sshape[-1]
            for i in range(n):
                df[..., i, i] += alpha  # TODO: waits for proper np.diagonal
            return f, df

#def timestep(f, sigma):
#    dt0 = 1.
#    dt = 1.
#    test = True
#    pout = True
#    start = True
#    while test:
#        fvalue = f(sigma)
#        cout = (fvalue > 0).any()
#        if start and not cout:  # return immediately if elastic step
#            return dt0, dt
#        dt = dt0/2.
#        if pout and cout:
#            dt0 = dt0 - dt
#        if not pout and not cout:
#            dt0 = dt0 + dt
#        if pout and not cout:
#            dt0 = dt0 + dt
#            return dt0, dt
#        if not pout and cout:
#            dt0 = dt0 + dt
#            return dt0, dt
#        pout = cout
#        start = False


if __name__ == '__main__':
    from fempy.fields.fields import Field
    from fempy.fields.algebra import transpose
    sigma = Field(np.random.rand(100, 3, 2, 2), 2)
    sigma = sigma + transpose(sigma)  # symmetrize
    dp = DruckerPrager(20.)
    # print dp.f(sigma, df=True)
    from fempy.testing import testmodule
    testmodule(__file__, '-v')


#class DruckerPrager(PlasticPotential):
#    def __init__(self, phi, c, mc='circumscribe'):
#        self.phi = phi
#        self.c = c
#        self.mc = mc
#
#    @property
#    def AB(self):
#        #def drucker_prager(sprin, phi, c):
#        phi = np.deg2rad(self.phi)
#        c = self.c
#        sn = np.sin(phi)
#        cs = np.cos(phi)
#        sqrt3 = np.sqrt(3.)
#        if self.mc == 'circumscribe':
#            d = sqrt3*(3.+sn)  # circumscribes Mohr-Coulomb
#        elif self.mc == 'inscribe':
#            d = sqrt3*(3.-sn)  # inscribes Mohr-Coulomb
#        else:
#            raise TypeError("No such coefficients implemented: %s" % self.mc)
#        A = 6*c*cs/d
#        B = 2*sn/d
#        return A, B
#
#    def fy(self, sprin, dfy=False):
#        A, B = self.AB
#        s1 = sprin[..., 0]
#        s2 = sprin[..., 1]
#        s3 = 0  # sprin[..., 2]
#        C = np.sqrt(((s1-s2)**2 + (s2-s3)**2 + (s3-s1)**2)/6.)
#        f = C - (A + B*(s1 + s2 + s3))
#        f = sprin.factory(f)
#        if dfy:
#            df1 = -B + (2*s1 - s2 - s3)/(6*C)
#            df2 = -B + (-s1 + 2*s2 - s3)/(6*C)
#            df3 = -B + (-s1 - s2 + 2*s3)/(6*C)
#            df = np.asarray([df1, df2])
#            df = np.rollaxis(df, 0, len(df.shape))
#            df = sprin.factory(df)
#            return f, df
#        return f
#
#    def dfy(self, sprin):
#        A, B = self.AB
#        s1 = sprin[..., 0]
#        s2 = sprin[..., 1]
#        s3 = 0  # sprin[..., 2]
#        C = np.sqrt(((s1-s2)**2 + (s2-s3)**2 + (s3-s1)**2)/6.)
#        df1 = -B + (2*s1 - s2 - s3)/(6*C)
#        df2 = -B + (-s1 + 2*s2 - s3)/(6*C)
#        df3 = -B + (-s1 - s2 + 2*s3)/(6*C)
#        df = np.asarray([df1, df2, df3])
#        df = np.rollaxis(df, 0, len(df.shape))
#        df = sprin.factory(df)
#        return df