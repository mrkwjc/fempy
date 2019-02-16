## Welcome to fempy!
Fempy is a pure python cross platform package for solving systems of PDEs by
finite element method. It provides abstractions for dealing with discretized
domains, fields on these domains, weak forms constructed with the fields and
for solving the resulting systems of equations. Linear, non linear and time
dependent problems can be solved with fempy.

## Installation
Best way to install fempy is to use `pip`:
```
pip install -U fempy
```
The only dependencies required are numpy, scipy and networkx. However,
for automatic meshing and preview of results, you will need also
[gmsh](https://gmsh.info/) executable in your path. You may choose to install
it with `pip` as well:
```
pip install -U gmsh-sdk
```

## Testing
Install `pytest`:
```
pip install -U pytest
```
and run all tests with:
```
pytest --pyargs fempy
```
Some examples are also included and can be executed as:
```
python -m fempy.examples.elastic
```
Note, that most examples need gmsh and a running display.

## Current sources
```
svn co http://geotech.p.lodz.pl:5080/svn/fempy/trunk fempy
```
Use login `guest` and password `guest`.