# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 19:20:23 2013

@author: mwojc
"""

import numpy as np
from igakit.nurbs import NURBS
from igakit.cad import bilinear


def rectangle():
    nrb = bilinear()
    nrb.refine(0, [0.2, 0.4, 0.6, 0.8])
    nrb.refine(1, [0.2, 0.4, 0.6, 0.8])
    nrb.elevate(0, 1)
    nrb.elevate(1, 1)
    return nrb

def rectangle_with_hole():
    # from Hughes, 2004
    U = [0, 0, 0, 0.5, 1, 1, 1]
    V = [0, 0, 0, 1, 1, 1]
    points = np.zeros((4, 3, 2))
    points[0, :] = [[-1, 0], [-2.5, 0], [-4, 0]]
    points[1, :] = [[-1, np.sqrt(2)-1], [-2.5, 0.75], [-4, 4]]
    points[2, :] = [[1-np.sqrt(2), 1], [-0.75, 2.5], [-4, 4]]
    points[3, :] = [[0, 1], [0, 2.5], [0, 4]]
    weights = np.zeros((4, 3))
    weights[0, :] = [1, 1, 1]
    weights[1, :] = [(1 + 1/np.sqrt(2))/2., 1, 1]
    weights[2, :] = [(1 + 1/np.sqrt(2))/2., 1, 1]
    weights[3, :] = [1, 1, 1]
    from scipy import rand
    nrb = NURBS([U, V], control=points, weights=weights) #+5*rand(4,3))
    return nrb


# Testing, plotting
if __name__ == '__main__':
    nrb = rectangle_with_hole()
    #nrb.refine(0, [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    #nrb.refine(1, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        
    from igakit.plot import plt
    plt.use('mayavi')
    #plt.use('matplotlib')
    
    plt.figure()
    plt.cpoint(nrb)
    plt.cwire(nrb)#, mode='tube')
    #plt.kpoint(nrb)
    #plt.kwire(nrb)#, mode='tube')
    plt.plot(nrb, opacity=0.1)
    
#    plt.figure()
#    plt.kplot(nrb, color=(0,0,1))
#    plt.plot(nrb)
    
    #plt.show()