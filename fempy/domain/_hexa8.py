# -*- coding: utf-8 -*-
"""
Created on Tue Jul 25 11:00:15 2023

@author: mwojc
"""
from sympy import *

init_printing()
xi, et, ze = symbols('xi et ze')
xii, eti, zei = symbols('xii eti zei')

shp = [None]*8
shp[0] = (1-xi)*(1-et)*(1-ze)/8.
shp[1] = (1+xi)*(1-et)*(1-ze)/8.
shp[2] = (1+xi)*(1+et)*(1-ze)/8.
shp[3] = (1-xi)*(1+et)*(1-ze)/8.
shp[4] = (1-xi)*(1-et)*(1+ze)/8.
shp[5] = (1+xi)*(1-et)*(1+ze)/8.
shp[6] = (1+xi)*(1+et)*(1+ze)/8.
shp[7] = (1-xi)*(1+et)*(1+ze)/8.

# Generate derivatives
shpd = []
for i in range(8):
    shpd.append([])
    for j, var in enumerate([xi, et, ze]):
        res = shp[i].diff(var).simplify()
        shpd[-1].append(res)
# Print for elems.py ...
print('')
for i in range(8):
    for j in range(3):
        s = f'        dshp[{i}, {j}] = {shpd[i][j]}'
        print(s)

# Generate second derivatives
shpd2 = []
for i in range(8):
    shpd2.append([])
    for j in range(3):
        shpd2[-1].append([])
        for k, var in enumerate([xi, et, ze]):
            res = shpd[i][j].diff(var).simplify()
            shpd2[-1][-1].append(res)
# Print for elems.py ...
print('')
for i in range(8):
    for j in range(3):
        for k in range(3):
            s = f'        dshp2[{i}, {j}, {k}] = {shpd2[i][j][k]}'
            print(s)
