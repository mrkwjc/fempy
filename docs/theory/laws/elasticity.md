# Elasticity

Linear elasticity at small strains is the simplest material law in
fempy, and it is also a part of many other laws. It is implemented in
{class}`~fempy.materials.Elastic`, which accepts a stiffness tensor of
any symmetry. The stiffness tensors are built from the engineering
constants by the functions of {mod}`fempy.materials`. Isotropic,
orthotropic and transversely isotropic materials are covered, and the
tensors can be rotated to the axes of the body. In what follows, the
constitutive equation is given first. Then the stiffness tensors of the
different symmetries are described. Finally, the elastic forms of the
two-dimensional problems are presented. The notation follows [Notation
and conventions](../notation.md).

## Constitutive equation

The stress is a linear function of the strain, and the strain energy
density $W$ is a quadratic one:

$$
\boldsymbol{\sigma} = \mathbb{C} : \boldsymbol{\varepsilon},
\qquad
W = \tfrac{1}{2} \, \boldsymbol{\varepsilon} : \mathbb{C} :
\boldsymbol{\varepsilon}.
$$ (el-stress)

Owing to the major symmetry of $\mathbb{C}$, the stress is the
derivative of the energy, i.e. $\boldsymbol{\sigma} = \partial W /
\partial \boldsymbol{\varepsilon}$. The stiffness is required to be
positive definite, which means that $W > 0$ for every non-zero strain.
This requirement imposes bounds on the elastic constants of each
symmetry, as described below. It should be noted that fempy does not
check these bounds.

The law has no state, and its tangent is equal to the stiffness itself.
Therefore the law is of the linearity "constant" (see
{mod}`fempy.linearity`). This means that a step of a model whose laws
are all elastic requires a single linear solve, without Newton's
iterations. The stiffness may also vary in space. In this case it is
given as a field of tensors, e.g. an {class}`~fempy.fields.eField` with
one stiffness per element, or a {class}`~fempy.fields.gField` with one
stiffness per Gauss point. Moreover, like any parameter of a law, the
stiffness may be traced by JAX. Thus the derivatives of a solution with
respect to the elastic constants, or with respect to the orientations of
the material, are obtained by automatic differentiation. The symbol
corresponds to the argument of the law as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbb{C}$ | `C` | the stiffness tensor, or a field of them |

## Stiffness tensors

### Isotropy

The isotropic stiffness {eq}`eq-isotropic`, defined in the notation
page, is built by {func}`~fempy.materials.isotropic` from Young's
modulus $E$ and Poisson's ratio $\nu$. The Lamé constants and the bulk
modulus are then given by:

$$
\lambda = \frac{E \nu}{(1 + \nu)(1 - 2 \nu)}, \qquad
\mu = G = \frac{E}{2 (1 + \nu)}, \qquad
K = \frac{E}{3 (1 - 2 \nu)}.
$$ (el-lame)

The isotropic stiffness is positive definite if and only if $K > 0$ and
$G > 0$, i.e. for $E > 0$ and $-1 < \nu < \tfrac{1}{2}$. As $\nu$
approaches $\tfrac{1}{2}$, the bulk modulus grows without bound and the
material becomes incompressible.

The two parts of Eq. {eq}`eq-isotropic` can also be built separately, by
{func}`~fempy.materials.bulk` and {func}`~fempy.materials.shear`. The
first part acts on the volume and the second one on the shape, as
follows:

$$
\mathbb{C} = 3 K \, \mathbb{P}_{vol} + 2 G \, \mathbb{P}_{dev},
\qquad
3 K \, \mathbb{P}_{vol} : \boldsymbol{\varepsilon}
= K \operatorname{tr} \boldsymbol{\varepsilon} \, \mathbf{I},
\qquad
2 G \, \mathbb{P}_{dev} : \boldsymbol{\varepsilon}
= 2 G \operatorname{dev} \boldsymbol{\varepsilon}.
$$ (el-split)

This split is used, for example, to describe different relaxations of
the volume and the shape in {class}`~fempy.materials.Viscoelastic`.
Conversely, the bulk modulus of any stiffness in $d$ dimensions is
defined as the mean stress per unit volumetric strain. It is computed by
{func}`~fempy.materials.bulk_modulus` as:

$$
K_d = \frac{1}{d^2} \sum_{i, j \le d} C_{iijj}.
$$ (el-bulk-modulus)

In three dimensions it is equal to $K$ of Eq. {eq}`eq-isotropic-part`.
For an isotropic stiffness in plane strain, where $d = 2$, it is equal
to $\lambda + \mu$.

### Orthotropy

An orthotropic material has three planes of symmetry, which are normal
to its material axes 1, 2 and 3. Its stiffness is built by
{func}`~fempy.materials.orthotropic`. In the material axes, the
stiffness is given by the inverse of the compliance matrix, written in
the Voigt order of the notation page{footcite:p}`jones1999`:

$$
\mathbf{C}_v = \mathbf{S}^{-1}, \qquad
\mathbf{S} =
\begin{bmatrix}
1 / E_1 & -\nu_{12} / E_1 & -\nu_{13} / E_1 & 0 & 0 & 0 \\
-\nu_{12} / E_1 & 1 / E_2 & -\nu_{23} / E_2 & 0 & 0 & 0 \\
-\nu_{13} / E_1 & -\nu_{23} / E_2 & 1 / E_3 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 / G_{23} & 0 & 0 \\
0 & 0 & 0 & 0 & 1 / G_{13} & 0 \\
0 & 0 & 0 & 0 & 0 & 1 / G_{12}
\end{bmatrix}.
$$ (el-orthotropic)

The matrix contains nine constants. These are Young's moduli $E_i$ along
the axes, the shear moduli $G_{ij}$ in the planes of the axes, and
Poisson's ratios $\nu_{ij}$, $i < j$. The ratio $\nu_{ij}$ describes the
contraction along the axis $j$ under a stress along the axis $i$. The
other three ratios follow from the symmetry of $\mathbf{S}$, i.e.
$\nu_{ji} = \nu_{ij} E_j / E_i$. The stiffness is positive definite if
and only if the moduli are positive and the following conditions
hold{footcite:p}`lempriere1968`:

$$
\begin{aligned}
&|\nu_{ij}| < \sqrt{E_i / E_j}, \quad i < j, \\
&1 - \nu_{12}^2 \frac{E_2}{E_1} - \nu_{13}^2 \frac{E_3}{E_1}
- \nu_{23}^2 \frac{E_3}{E_2}
- 2 \nu_{12} \nu_{13} \nu_{23} \frac{E_3}{E_1} > 0.
\end{aligned}
$$ (el-orthotropic-bounds)

Thus, unlike in an isotropic material, Poisson's ratios may exceed
$\tfrac{1}{2}$ when the moduli differ enough.

### Transverse isotropy

A transversely isotropic material, e.g. a composite with parallel
fibres, is isotropic in the planes normal to its axis of symmetry. In
fempy, this is the axis 1
({func}`~fempy.materials.transversely_isotropic`). Such a material is a
special case of the orthotropic material {eq}`el-orthotropic`, with:

$$
E_3 = E_2, \qquad \nu_{13} = \nu_{12}, \qquad G_{13} = G_{12},
\qquad G_{23} = \frac{E_2}{2 (1 + \nu_{23})}.
$$ (el-transverse)

It is thus described by five constants, $E_1$, $E_2$, $\nu_{12}$,
$\nu_{23}$ and $G_{12}$. The last relation in Eq. {eq}`el-transverse`
expresses the isotropy in the plane $(2, 3)$.

### Other symmetries

A stiffness of any other symmetry, e.g. a monoclinic one with 13
constants or a general one with 21, is given by its Voigt matrix. This
matrix must be symmetric and positive definite, and it is converted into
the tensor by {func}`~fempy.materials.from_voigt`. Conversely,
{func}`~fempy.materials.voigt` gives the matrix of a tensor, e.g. in
order to display it.

### Orientation

The stiffness tensors described above are written in the material axes.
Let the rotation $\mathbf{Q}$ have the material axis $i$ as its column
$i$. Then the stiffness in the axes of the body is given by
({func}`~fempy.materials.rotate`):

$$
C'_{ijkl} = Q_{ia} Q_{jb} Q_{kc} Q_{ld} \, C_{abcd}.
$$ (el-rotate)

The rotation by the angle $a$ about the unit vector $\mathbf{n}$,
according to the right-hand rule, follows from Rodrigues' formula
({func}`~fempy.materials.rotation`):

$$
\mathbf{Q} = \cos a \, \mathbf{I} + \sin a \, [\mathbf{n}]_\times
+ (1 - \cos a) \, \mathbf{n} \otimes \mathbf{n},
$$ (el-rodrigues)

where $[\mathbf{n}]_\times$ is the skew matrix of the cross product,
i.e. $[\mathbf{n}]_\times \mathbf{v} = \mathbf{n} \times \mathbf{v}$. By
default, $\mathbf{n}$ is the $z$ axis, about which the material of a
two-dimensional domain is rotated in its plane. An array of angles, e.g.
the angles of the fibres in each element, gives an array of rotations,
and thus a field of stiffness tensors.

## Two-dimensional problems

The assumptions about the third direction were introduced in the
notation page. Let us now consider the forms they take for an elastic
law.

In *plane strain*, the out-of-plane stress does not vanish. It follows
from the in-plane strain and, in an isotropic material, also from the
in-plane stresses:

$$
\sigma_{zz} = C_{zzkl} \, \varepsilon_{kl} = \nu \left( \sigma_{xx}
+ \sigma_{yy} \right).
$$ (el-plane-strain)

In *plane stress*, the out-of-plane strains $\mathbf{e} =
(\varepsilon_{zz}, \varepsilon_{yz}, \varepsilon_{xz})$ are those for
which $\sigma_{zz} = \sigma_{yz} = \sigma_{xz} = 0$. Since the stress of
an elastic law is linear in these strains, they are found in one step,
without local iterations. Let the Voigt components be split into the
in-plane ones, $p = (xx, yy, xy)$, and the out-of-plane ones, $o = (zz,
yz, xz)$. The in-plane stress is then given by the condensed stiffness:

$$
\bar{\mathbf{C}} = \mathbf{C}_{pp} - \mathbf{C}_{po} \,
\mathbf{C}_{oo}^{-1} \, \mathbf{C}_{op} = \mathbf{S}_{pp}^{-1},
$$ (el-plane-stress)

which is the inverse of the in-plane part of the compliance, for any
anisotropy. The tangent of the condensed law, obtained by automatic
differentiation, is equal to this matrix. In particular, for an
isotropic material the thickness strain is given by:

$$
\varepsilon_{zz} = -\frac{\nu}{1 - \nu} \left( \varepsilon_{xx}
+ \varepsilon_{yy} \right) = -\frac{\nu}{E} \left( \sigma_{xx}
+ \sigma_{yy} \right),
$$ (el-thickness-strain)

and the in-plane stress is that of Eq. {eq}`eq-isotropic`, with
$\lambda$ replaced by $\lambda^* = 2 \lambda \mu / (\lambda + 2 \mu) = E
\nu / (1 - \nu^2)$. An analysis gives the out-of-plane strains as the
field `"out_of_plane_strain"`.

In *generalized plane strain* ({class}`~fempy.model.OutOfPlane`), the
strain $\varepsilon_{zz}$ varies linearly over the section. Its three
coefficients are conjugate to the axial force and to the two bending
moments of $\sigma_{zz}$ over the section. Thus a long elastic prism
under an axial force $N$ has $\varepsilon_{zz} = N / (E A)$ and no
in-plane stress. Similarly, under a bending moment it has the stress
$\sigma_{zz}$ of the beam theory.

## Related laws

The elastic stiffness is a part of several other laws.
{class}`~fempy.materials.Plastic` and {class}`~fempy.materials.Damage`
take it as their argument `C`, and
{class}`~fempy.materials.Viscoelastic` takes it as its long-term
stiffness `C_inf`. Moreover, {class}`~fempy.materials.KelvinVoigt` adds
a viscous dashpot in parallel to a stiffness or to another law. Its
viscosity tensor has one of the forms given above, e.g. that of Eq.
{eq}`el-split`.

Strains of other origins are treated as *eigenstrains*
$\boldsymbol{\varepsilon}^*$, which are subtracted from the total
strain, i.e. $\boldsymbol{\sigma} = \mathbb{C} :
(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}^*)$. They are added
by the effects of {mod}`fempy.coupling`. In particular,
{class}`~fempy.coupling.ThermalExpansion` and
{class}`~fempy.coupling.HygroExpansion` add the thermal and the hygral
strains, while {class}`~fempy.coupling.InitialStress` adds the initial
stress $\boldsymbol{\sigma}_0$ as the eigenstrain $-\mathbb{C}^{-1} :
\boldsymbol{\sigma}_0$. Finally, a nonlinear elastic law can be written
as a subclass of {class}`~fempy.materials.Solid`. The example given
there is a shear modulus that decreases with the strain.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $W$ | strain energy density | |
| $d$ | dimension of a stiffness | `d` of {func}`~fempy.materials.bulk_modulus` |
| $K_d$ | bulk modulus in $d$ dimensions, Eq. {eq}`el-bulk-modulus` | {func}`~fempy.materials.bulk_modulus` |
| $E_i$, $G_{ij}$, $\nu_{ij}$ | Young's moduli, shear moduli and Poisson's ratios in the material axes | `E1`, `G12`, `nu12`, ... of {func}`~fempy.materials.orthotropic` |
| $\mathbf{C}_v$ | Voigt matrix of a stiffness | {func}`~fempy.materials.voigt`, {func}`~fempy.materials.from_voigt` |
| $\mathbf{S}$ | compliance matrix, $\mathbf{C}_v^{-1}$ | |
| $\mathbf{Q}$ | rotation, with the material axes as its columns | `Q` of {func}`~fempy.materials.rotate` |
| $C'_{ijkl}$ | stiffness in the axes of the body | {func}`~fempy.materials.rotate` |
| $a$ | angle of a rotation | `angle` of {func}`~fempy.materials.rotation` |
| $\mathbf{n}$ | unit vector of the axis of a rotation | `axis` of {func}`~fempy.materials.rotation` |
| $[\mathbf{n}]_\times$ | skew matrix of the cross product with $\mathbf{n}$ | |
| $\mathbf{e}$ | out-of-plane strains in plane stress | field `"out_of_plane_strain"` |
| $p$, $o$ | in-plane and out-of-plane Voigt components, as subscripts | |
| $\bar{\mathbf{C}}$ | condensed stiffness of plane stress | |
| $\lambda^*$ | Lamé constant of plane stress | |
| $N$, $A$ | axial force and area of a section | `force` of {class}`~fempy.model.OutOfPlane` |
| $\boldsymbol{\varepsilon}^*$ | eigenstrain | effects of {mod}`fempy.coupling` |
| $\boldsymbol{\sigma}_0$ | initial stress | `sigma0` of {class}`~fempy.coupling.InitialStress` |

## Verification

The law and the stiffness tensors are verified by the following tests:

- In `fempy/tests/test_materials.py`, the engineering constants are
  recovered from the compliance, and a transversely isotropic stiffness
  is shown to be invariant under rotations about its axis. Moreover, the
  solution is compared with the one obtained from the strain energy, and
  its derivative with respect to $E$ is checked.
- In `fempy/tests/test_plane_stress.py`, a plate under biaxial tractions
  is compared with Eq. {eq}`el-thickness-strain`, and a rotated
  orthotropic material with Eq. {eq}`el-plane-stress`. In addition, the
  condensed tangent is compared with finite differences.
- In `fempy/tests/test_generalized_plane.py`, an axial force, pure
  bending and a linear temperature distribution are considered.
- In `fempy/tests/test_analysis.py`, Lamé's thick cylinder is solved as
  an axisymmetric problem.

The law is also used in the following examples:

- {doc}`/examples/cantilever` presents a cantilever beam in plane
  stress. Its deflection is compared with Timoshenko's beam theory, and
  its bending stress with the closed-form solution.
- {doc}`/examples/rve_homogenization` computes the apparent stiffness of
  a composite cell under four kinds of boundary conditions. The results
  lie between the bounds of Reuss and Voigt.

## References

```{footbibliography}
```
