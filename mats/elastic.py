# -*- coding: utf-8 -*-
"""
Created on Mon Jul  1 11:35:28 2013

@author: mwojc
"""
import numpy as np


class Hookean(object):
    def __init__(self, E=1., v=0.):
        self.E = float(E)
        self.v = float(v)

    @property
    def lam(self):
        E = self.E
        v = self.v
        return (E*v)/((1.+v)*(1.-2.*v))

    @property
    def mu(self):
        E = self.E
        v = self.v
        return E/(2*(1.+v))

    def c(self, ndime=2):
        c = np.zeros((ndime,)*4)
        lam = self.lam
        mu = self.mu
        for i in xrange(ndime):
            for j in xrange(ndime):
                c[i, i, j, j] += lam
                c[j, i, j, i] += mu
                c[j, i, i, j] += mu
        return c


if __name__ == '__main__':
    mat = Hookean()
    print mat.c()