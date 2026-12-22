# Citing fempy

If fempy helps your research, please cite it. The reference is kept in
the file
[CITATION.cff](https://github.com/mrkwjc/fempy/blob/main/CITATION.cff)
of the repository, from which GitHub's "Cite this repository" button
gives it in the APA and BibTeX formats, with the DOI of the latest
version. In what follows, the reference is given in the BibTeX format,
with the DOI of all the versions, and the support that fempy has
received is acknowledged.

## Reference

In the BibTeX format, fempy is cited as follows.

```bibtex
@software{fempy,
  author = {Wojciechowski, Marek},
  title = {fempy: finite element method in {Python}, built on {JAX}},
  url = {https://github.com/mrkwjc/fempy},
  doi = {10.5281/zenodo.25490518},
  license = {Apache-2.0}
}
```

The DOI above stands for all the versions of fempy and resolves to the
latest one. The version that was used should be added in the field
`version`, so that the results can be reproduced; each version has also
its own DOI, given on [Zenodo](https://doi.org/10.5281/zenodo.25490518).
The version of an installed fempy is given by `fempy.__version__`.

## Acknowledgements

The development of fempy was supported by the European Regional
Development Fund (project RPLD.01.01.00-10-0003/18, realized at Łódź
University of Technology, Poland). The Polish high-performance computing
infrastructure PLGrid (HPC Center: WCSS) is gratefully acknowledged for
providing computer facilities and support within computational grant no.
PLG/2026/020435.

fempy is built on the work of others. Its automatic differentiation,
compilation and vectorization are those of JAX{footcite:p}`jax2018`, and
its arrays and sparse matrices are those of
NumPy{footcite:p}`harris2020` and SciPy{footcite:p}`virtanen2020`. The
optional solvers are PARDISO{footcite:p}`schenk2004` of the Intel oneMKL
library, called through
[pypardiso](https://github.com/haasad/PyPardiso), cuDSS of NVIDIA,
called through [nvmath-python](https://github.com/NVIDIA/nvmath-python),
and the algebraic multigrid of PyAMG{footcite:p}`bell2022`. The meshes
of the examples are made with Gmsh{footcite:p}`geuzaine2009`.

## References

```{footbibliography}
```
