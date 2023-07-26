# -*- coding: utf-8 -*-
"""
Created on Tue Jul 25 11:00:15 2023

@author: mwojc
"""
from sympy import *

init_printing()
xi, et = symbols('xi et')

shp = [None]*9
shp[0] = xi*(1-xi)*et*(1-et)/4.
shp[1] = -xi*(1+xi)*et*(1-et)/4.
shp[2] = xi*(1+xi)*et*(1+et)/4.
shp[3] = -xi*(1-xi)*et*(1+et)/4.
shp[4] = -(1+xi)*(1-xi)*(1-et)*et/2.
shp[5] = xi*(1+xi)*(1+et)*(1-et)/2.
shp[6] = (1+xi)*(1-xi)*(1+et)*et/2.
shp[7] = -xi*(1-xi)*(1-et)*(1+et)/2.
shp[8] = (1-xi**2)*(1-et**2)

# Generate derivatives
shpd = []
for i in range(9):
    shpd.append([])
    for j, var in enumerate([xi, et]):
        res = shp[i].diff(var).simplify()
        shpd[-1].append(res)
# Print for elems.py ...
print('')
for i in range(9):
    for j in range(2):
        s = f'        dshp[{i}, {j}] = {shpd[i][j]}'
        print(s)

# Generate second derivatives
shpd2 = []
for i in range(9):
    shpd2.append([])
    for j in range(2):
        shpd2[-1].append([])
        for k, var in enumerate([xi, et]):
            res = shpd[i][j].diff(var).simplify()
            shpd2[-1][-1].append(res)
# Print for elems.py ...
print('')
for i in range(9):
    for j in range(2):
        for k in range(2):
            s = f'        dshp2[{i}, {j}, {k}] = {shpd2[i][j][k]}'
            print(s)
