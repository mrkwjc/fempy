# -*- coding: utf-8 -*-
"""
Created on Tue Jul 25 11:00:15 2023

@author: mwojc
"""
from sympy import *
import numpy as np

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
          [+0, +1, +1],  # 19
          [+0, +0, -1],  # 20
          [+0, -1, +0],  # 21
          [-1, +0, +0],  # 22
          [+1, +0, +0],  # 23
          [+0, +1, +0],  # 24
          [+0, +0, +1],  # 25
          [+0, +0, +0]]  # 26

# https://www.mdpi.com/2075-1702/11/3/326
N1 = (1+xi*xii)*(1+et*eti)*(1+ze*zei)*(xi*xii)*(et*eti)*(ze*zei)/8.

N2 = (1-ze**2)*(1+xi*xii)*(1+et*eti)*(xi*xii)*(et*eti)/4.
N3 = (1-xi**2)*(1+et*eti)*(1+ze*zei)*(et*eti)*(ze*zei)/4.
N4 = (1-et**2)*(1+xi*xii)*(1+ze*zei)*(xi*xii)*(ze*zei)/4.

N5 = (1-xi**2)*(1-et**2)*(1+ze*zei)*(ze*zei)/2.
N6 = (1-et**2)*(1-ze**2)*(1+xi*xii)*(xi*xii)/2.
N7 = (1-xi**2)*(1-ze**2)*(1+et*eti)*(et*eti)/2.

N8 = (1-xi**2)*(1-et**2)*(1-ze**2)

# Generate shape functions
shp = [None]*27
for i in [0, 1, 2, 3, 4, 5, 6, 7]:
    u, v, w = ncoors[i]
    res = N1.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [10, 12, 14, 15]:  # ze = 0
    u, v, w = ncoors[i]
    res = N2.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [8, 13, 16, 19]:  # xi = 0
    u, v, w = ncoors[i]
    res = N3.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [9, 11, 17, 18]:  # et = 0
    u, v, w = ncoors[i]
    res = N4.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [20, 25]:  # xi, et = 0
    u, v, w = ncoors[i]
    res = N5.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [22, 23]:  # et, ze = 0
    u, v, w = ncoors[i]
    res = N6.subs({xii: u, eti: v, zei: w})
    shp[i] = res
for i in [21, 24]:  # xi, ze = 0
    u, v, w = ncoors[i]
    res = N7.subs({xii: u, eti: v, zei: w})
    shp[i] = res
shp[26] = N8
# Print for elems.py ...
for i, s in enumerate(shp):
    s = f'        shp[{i}] = {s}'
    print(s)

# Generate derivatives
shpd = []
for i in range(27):
    shpd.append([])
    for j, var in enumerate([xi, et, ze]):
        res = shp[i].diff(var).simplify()
        shpd[-1].append(res)
# Print for elems.py ...
print('')
for i in range(27):
    for j in range(3):
        s = f'        dshp[{i}, {j}] = {shpd[i][j]}'
        print(s)

# Generate second derivatives
shpd2 = []
for i in range(27):
    shpd2.append([])
    for j in range(3):
        shpd2[-1].append([])
        for k, var in enumerate([xi, et, ze]):
            res = shpd[i][j].diff(var).simplify()
            shpd2[-1][-1].append(res)
# Print for elems.py ...
print('')
for i in range(27):
    for j in range(3):
        for k in range(3):
            s = f'        dshp2[{i}, {j}, {k}] = {shpd2[i][j][k]}'
            print(s)
