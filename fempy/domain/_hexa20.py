# -*- coding: utf-8 -*-
"""
Created on Tue Jul 25 11:00:15 2023

@author: mwojc
"""
from sympy import *

init_printing()
xi, et, ze = symbols('xi et ze')
xii, eti, zei = symbols('xii eti zei')

# Coors in gmsh order
ncoors = [[-1, -1, -1],  # 0
          [+1, -1, -1],  # 1
          [+1, +1, -1],  # 2
          [-1, +1, -1],  # 3
          [-1, -1, +1],  # 4
          [+1, -1, +1],  # 5
          [+1, +1, +1],  # 6
          [-1, +1, +1],  # 7
          [+0, -1, -1],  # 8
          [-1, +0, -1],  # 9
          [-1, -1, +0],  # 10
          [+1, +0, -1],  # 11
          [+1, -1, +0],  # 12
          [+0, +1, -1],  # 13
          [+1, +1, +0],  # 14
          [-1, +1, +0],  # 15
          [+0, -1, +1],  # 16
          [-1, +0, +1],  # 17
          [+1, +0, +1],  # 18
          [+0, +1, +1]]  # 19

# From LEON LAPIDUS & GEORGE F. PINDER "Numerical solution...", 1999
N1 = (1+xi*xii)*(1+et*eti)*(1+ze*zei)*(xi*xii+et*eti+ze*zei-2)/8.
N2 = (1-ze**2)*(1+xi*xii)*(1+et*eti)/4.
N3 = (1-xi**2)*(1+et*eti)*(1+ze*zei)/4.
N4 = (1-et**2)*(1+xi*xii)*(1+ze*zei)/4.

# Generate shape functions
shp = [None]*20
for i in [0, 1, 2, 3, 4, 5, 6, 7]:
    u, v, w = ncoors[i]
    res = N1.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [10, 12, 14, 15]:
    u, v, w = ncoors[i]
    res = N2.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [8, 13, 16, 19]:
    u, v, w = ncoors[i]
    res = N3.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [9, 11, 17, 18]:
    u, v, w = ncoors[i]
    res = N4.subs({xii: u, eti: v, zei: w})
    shp[i] = res
# Print for elems.py ...
for i, s in enumerate(shp):
    s = f'        shp[{i}] = {s}'
    print(s)

# Generate derivatives
shpd = []
for i in range(20):
    shpd.append([])
    for j, var in enumerate([xi, et, ze]):
        res = shp[i].diff(var).simplify()
        shpd[-1].append(res)
# Print for elems.py ...
print('')
for i in range(20):
    for j in range(3):
        s = f'        dshp[{i}, {j}] = {shpd[i][j]}'
        print(s)

# Generate second derivatives
shpd2 = []
for i in range(20):
    shpd2.append([])
    for j in range(3):
        shpd2[-1].append([])
        for k, var in enumerate([xi, et, ze]):
            res = shpd[i][j].diff(var).simplify()
            shpd2[-1][-1].append(res)
# Print for elems.py ...
print('')
for i in range(20):
    for j in range(3):
        for k in range(3):
            s = f'        dshp2[{i}, {j}, {k}] = {shpd2[i][j][k]}'
            print(s)
