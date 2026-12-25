# Weak form and discretization

The finite element method replaces the differential equations of a
problem by a finite system of algebraic equations. The equations are
first written in the *weak form*, i.e. as integrals over the domain. The
unknown field is then interpolated from its values at the nodes of a
mesh, and the integrals are evaluated numerically at a few points of
each element. All the physics of fempy, and the kernels defined by the
user, are discretized in this way. In what follows, the weak form of the
equilibrium of a solid is given first, together with the measure of the
domain. Then the interpolation of the unknown and the geometry of the
elements are presented. Next, the residual and the tangent are assembled
from the integrand at the Gauss points. Finally, the elements and the
quadrature rules are described, including the reduced integration and
the rules of the terms without derivatives. The notation follows
[Notation and conventions](../notation.md), and the presentation follows
the textbooks of Zienkiewicz et al.{footcite:p}`zienkiewicz2013` and
Hughes{footcite:p}`hughes2000`.

## Weak form

Let us consider a body occupying the domain $\Omega$, with the boundary
$\partial\Omega$ and the outward normal $\mathbf{n}$. The body is loaded
by the body force $\mathbf{b}$ per unit volume, and its density is
$\rho$. On a part $\Gamma_u$ of the boundary the displacement is
prescribed, and on the remaining part $\Gamma_t$ the traction
$\bar{\mathbf{t}}$ is given. The equation of motion and the boundary
conditions are then given by:

$$
\nabla \cdot \boldsymbol{\sigma} + \mathbf{b} = \rho \, \ddot{\mathbf{u}} \quad \text{in } \Omega,
\qquad
\mathbf{u} = \bar{\mathbf{u}} \quad \text{on } \Gamma_u,
\qquad
\boldsymbol{\sigma} \, \mathbf{n} = \bar{\mathbf{t}} \quad \text{on } \Gamma_t.
$$ (wf-equilibrium)

where $\bar{\mathbf{u}}$ is the prescribed displacement, and the dots
denote the derivatives with respect to time. The equation of motion is
multiplied by a test function $\mathbf{v}$, which vanishes on
$\Gamma_u$, and integrated over the domain. Integration by parts and the
symmetry of the stress then give the *principle of virtual work*:

$$
\int_\Omega \rho \, \ddot{\mathbf{u}} \cdot \mathbf{v} \, dV
+ \int_\Omega \boldsymbol{\sigma} : \boldsymbol{\varepsilon}(\mathbf{v}) \, dV
= \int_\Omega \mathbf{b} \cdot \mathbf{v} \, dV
+ \int_{\Gamma_t} \bar{\mathbf{t}} \cdot \mathbf{v} \, dA,
$$ (wf-virtual-work)

which holds for every such $\mathbf{v}$. Here
$\boldsymbol{\varepsilon}(\mathbf{v}) = \operatorname{sym} \nabla
\mathbf{v}$ is the strain of the test function, as in Eq.
{eq}`eq-strain`. The stress is given by the law of the material as a
function of the strain and of the state at $t_n$. Thus the second term
is in general nonlinear in $\mathbf{u}$. In a Kelvin-Voigt material, the
stress also includes the viscous stress $\mathbb{D} :
\dot{\boldsymbol{\varepsilon}}$ of Eq. {eq}`ve-kelvin`. The weak form of
the balance of a transported quantity has the same structure, and it is
given in [Diffusion and storage](../laws/diffusion.md#balance-equation).

In fempy, the right-hand side of Eq. {eq}`wf-virtual-work` consists of
the loads ({class}`~fempy.model.Load`). A load adds the integral $\int
(\mathbf{f} \cdot \mathbf{v} + \mathbf{F} : \nabla \mathbf{v}) \, dV$
over the domain or over a part of its boundary. The value $\mathbf{f}$
is a body force, a traction or a source, and $\mathbf{F}$ is a value
conjugate to the gradient. For example, $\mathbf{F} =
-\boldsymbol{\sigma}_0$ for an initial stress $\boldsymbol{\sigma}_0$,
which adds to the stress given by the law. The weight $\rho \mathbf{g}$
and the inertial force $-\rho \mathbf{a}$ of an accelerating frame are
the body forces of the density ({class}`~fempy.model.Gravity`,
{class}`~fempy.model.Acceleration`). Other boundary terms depend on the
unknown itself or on its rate, e.g. the elastic supports of
{class}`~fempy.model.Springs` and the viscous dashpots of
{class}`~fempy.model.Dashpot`. They are added to the left-hand side. The
springs contribute to the tangent, and the dashpots to the damping
matrix described in [](#residual-and-tangent).

The weak forms of all the physics are special cases of a general form.
Let $\mathbf{u}$ denote now an unknown field of any number of
components. The weak form is then the requirement that:

$$
\int_\Omega \mathcal{W}(\mathbf{v}, \nabla \mathbf{v}, \mathbf{u}, \nabla \mathbf{u}, \mathbf{x}) \, dV = 0
$$ (wf-general)

for every test function $\mathbf{v}$, where the integrand $\mathcal{W}$
is linear in $\mathbf{v}$ and $\nabla \mathbf{v}$. For example, the
static part of Eq. {eq}`wf-virtual-work` gives $\mathcal{W} =
\boldsymbol{\sigma} : \boldsymbol{\varepsilon}(\mathbf{v}) - \mathbf{b}
\cdot \mathbf{v}$. Such an integrand is given to fempy by
{func}`~fempy.assembly.weak`, and a {class}`~fempy.model.Model` takes it
in place of a law. Many problems derive from an energy density
$\psi(\mathbf{u}, \nabla \mathbf{u}, \mathbf{x})$, e.g. a hyperelastic
solid at large strains. The integrand is then the directional derivative
of the energy, given by:

$$
\mathcal{W} = \frac{\partial \psi}{\partial \mathbf{u}} \cdot \mathbf{v} + \frac{\partial \psi}{\partial \nabla \mathbf{u}} : \nabla \mathbf{v},
$$ (wf-energy)

and the energy density itself is given to fempy by
{func}`~fempy.assembly.energy`. It should be noted that a weak form need
not derive from an energy, e.g. that of advection. Its tangent is then
not symmetric.

### Measure of the domain

A mesh may represent only a part of the body, e.g. the mid-plane of a
plate, the axis of a bar or the section of an axisymmetric body. The
volume of the body is then related to the mesh by the *measure* $\chi$
of the domain, as follows:

$$
dV = \chi \, d\Omega,
$$ (wf-measure)

where $d\Omega$ is the element of length, area or volume of the mesh
itself. The measure is the thickness of a plate, the cross-section of a
bar or the circumference $2 \pi r$ of an axisymmetric body at the radius
$r$, and $\chi = 1$ otherwise. It is set by {meth}`Domain.with_measure
<fempy.domain.Domain.with_measure>`. The thickness and the cross-section
are given as a constant, as values at the nodes or as values per
element. Every integral over the domain and over its parts includes the
measure. Thus a traction on the edge of a plate is given per unit area,
and it is multiplied by the thickness.

An axisymmetric body is described in the $(r, z)$ plane, as explained in
[Notation and conventions](../notation.md#two-dimensional-problems). Its
hoop strain $\varepsilon_{\theta\theta} = u_r / r$ depends on the
displacement itself, and not only on its gradient. The internal virtual
work thus takes the form:

$$
\int_\Omega \boldsymbol{\sigma} : \boldsymbol{\varepsilon}(\mathbf{v}) \, dV
= \int_\Omega \left( \sum_{i, j \in \{r, z\}} \sigma_{ij} \, \frac{\partial v_i}{\partial x_j}
+ \sigma_{\theta\theta} \, \frac{v_r}{r} \right) 2 \pi r \, d\Omega,
$$ (wf-axisymmetric)

where $\sigma_{\theta\theta}$ is the hoop stress. The loads and the
fluxes are taken over the full circle as well.

## Discretization

### Interpolation and geometry

The domain is divided into elements. In each element, the unknown is
interpolated from its values $\mathbf{u}_a$ at the $n_e$ nodes of the
element. The *shape functions* $N_a(\boldsymbol{\xi})$ are functions of
the local coordinates $\boldsymbol{\xi}$ of a reference element. The
elements are *isoparametric*, i.e. the same shape functions also map the
reference element onto the element:

$$
\mathbf{u}(\boldsymbol{\xi}) = \sum_{a=1}^{n_e} N_a(\boldsymbol{\xi}) \, \mathbf{u}_a,
\qquad
\mathbf{x}(\boldsymbol{\xi}) = \sum_{a=1}^{n_e} N_a(\boldsymbol{\xi}) \, \mathbf{x}_a,
$$ (wf-interpolation)

where $\mathbf{x}_a$ are the coordinates of the nodes. The test function
is interpolated in the same way, as in the Galerkin method. The
derivatives with respect to the global coordinates follow from the
Jacobian of the mapping. The Jacobian, the gradients of the shape
functions and the element of volume are given by:

$$
\mathbf{J} = \frac{\partial \mathbf{x}}{\partial \boldsymbol{\xi}} = \sum_{a=1}^{n_e} \mathbf{x}_a \otimes \frac{\partial N_a}{\partial \boldsymbol{\xi}},
\qquad
\nabla N_a = \mathbf{J}^{-T} \, \frac{\partial N_a}{\partial \boldsymbol{\xi}},
\qquad
d\Omega = \det \mathbf{J} \, d\boldsymbol{\xi}.
$$ (wf-jacobian)

The derivatives $\partial N_a / \partial \boldsymbol{\xi}$ are obtained
by automatic differentiation of the shape functions ({meth}`Element.d
<fempy.elements.Element.d>`). The quantities of Eq. {eq}`wf-jacobian`
are evaluated by {meth}`~fempy.elements.Element.jac`,
{meth}`~fempy.elements.Element.det` and
{meth}`~fempy.elements.Element.gnk`.

An element may have fewer dimensions than the space, e.g. a bar in a
plane, the edge of a plate or a face of a solid. Its Jacobian is then a
rectangular matrix. In this case the determinant and the inverse in Eq.
{eq}`wf-jacobian` are replaced by their generalized forms:

$$
\det \mathbf{J} \;\to\; \sqrt{\det \left( \mathbf{J}^T \mathbf{J} \right)},
\qquad
\mathbf{J}^{-1} \;\to\; \left( \mathbf{J}^T \mathbf{J} \right)^{-1} \mathbf{J}^T,
$$ (wf-manifold)

and the gradients are tangential to the element. The boundary of a
domain consists of such elements. Its Gauss points and its outward
normals are obtained from the elements to which the faces belong.

The values of the unknown at the nodes are the *degrees of freedom*. An
unknown with $k$ components has the degrees of freedom numbered node by
node, i.e. the component $i$ at the node $a$ is the degree of freedom $a
k + i$, with both indices counted from zero. The nodes are those of the
whole domain. Thus the vectors and the matrices assembled on a part of
the domain, e.g. on its boundary, have the same numbering, and they are
simply added to those of the domain.

### Residual and tangent

Let us collect the value and the gradient of the unknown at a point in
the matrix $\mathbf{z} = [\mathbf{u}, \nabla \mathbf{u}]$ of the shape
$k \times (1 + d)$, where $d$ is the dimension of the space. Its column
$\alpha = 0$ holds the value, and the columns $\alpha = 1, \dots, d$
hold the derivatives. The matrix $\boldsymbol{\zeta} = [\mathbf{v},
\nabla \mathbf{v}]$ of the test function is defined in the same way.
Since the integrand of Eq. {eq}`wf-general` is linear in the test
function, it can be written as $\mathcal{W} = S_{i\alpha} \,
\zeta_{i\alpha}$, where $S_{i\alpha} = \partial \mathcal{W} / \partial
\zeta_{i\alpha}$ depends on $\mathbf{z}$ and $\mathbf{x}$ only. Let
$\boldsymbol{\varphi}_a = [N_a, \nabla N_a]$ denote the shape function
of the node $a$ together with its gradient, and $\mathbf{e}_i$ the unit
vector of the component $i$. The test function $\mathbf{v} = N_a
\mathbf{e}_i$, for which $\zeta_{j\alpha} = \delta_{ij} \,
\varphi_{a\alpha}$, then gives the *residual*:

$$
r_{ai}(\mathbf{u}) = \sum_g dv_g \, \varphi_{a\alpha}(\boldsymbol{\xi}_g) \, S_{i\alpha}(\mathbf{z}_g, \mathbf{x}_g),
$$ (wf-residual)

where the sum runs over the Gauss points $g$ of all the elements that
contain the node $a$, and $dv_g$ are the weights of the integration
described in [](#quadrature). The subscript $g$ marks the values at the
point $g$. The derivative of the residual with respect to the degrees of
freedom is the *tangent*, given by:

$$
K_{aibj} = \frac{\partial r_{ai}}{\partial u_{bj}} = \sum_g dv_g \, \varphi_{a\alpha} \, H_{i\alpha j\beta} \, \varphi_{b\beta},
\qquad
H_{i\alpha j\beta} = \frac{\partial S_{i\alpha}}{\partial z_{j\beta}}.
$$ (wf-tangent)

In fempy, the derivatives $\mathbf{S}$ and $\mathbf{H}$ are obtained at
each Gauss point by automatic differentiation of the
integrand{footcite:p}`jax2018`. $\mathbf{S}$ is the gradient of
$\mathcal{W}$ with respect to $\boldsymbol{\zeta}$, and $\mathbf{H}$ is
the derivative of $\mathbf{S}$ in the forward mode. For an energy
density, $\mathbf{S} = \partial \psi / \partial \mathbf{z}$ and
$\mathbf{H} = \partial^2 \psi / \partial \mathbf{z}^2$, which is
symmetric. Alternatively, the residual of a whole element can be
differentiated with respect to its degrees of freedom. The results are
the same, but the differentiation at the Gauss points is about twice as
fast, at the cost of larger temporary arrays. The method of the kernels
made by {func}`~fempy.assembly.energy` and {func}`~fempy.assembly.weak`
is chosen by {func}`~fempy.assembly.set_method`, while the kernels of a
{class}`~fempy.model.Model` always differentiate at the Gauss points.
The assembly is also differentiable with respect to the parameters of
the integrand and the coordinates of the nodes.

The temporary arrays of the differentiation at the Gauss points, i.e.
the basis $\varphi_{a\alpha}$ at every point and the matrices of the
elements, take several kilobytes per element. For a hexahedron of heat
conduction, this is about 6 kB, i.e. about a hundred times its share of
the solution. Therefore, the elements of a large mesh are assembled in
chunks, so that the temporaries of only one chunk exist at a time. The
size of a chunk follows from the intermediates of the kernel of one
element, within the memory set by
{func}`~fempy.assembly.set_chunk_memory`. Moreover, in a reverse pass of
differentiation the kernels are evaluated again, instead of keeping
their temporaries, in particular the basis at the Gauss points. For the
steady heat conduction in a slab of 524 288 hexahedra, with about one
million nodes, the peak memory of a GPU (V100S) is thereby reduced from
3.8 to 1.3 GiB for the solution and from 5.3 to 2.0 GiB for its
gradient, while the times remain the same.

For a solid, $S_{i\alpha} = \sigma_{i\alpha}$ for $\alpha = 1, \dots,
d$, and $H_{i\alpha j\beta} = \partial \sigma_{i\alpha} / \partial
(\partial u_j / \partial x_\beta)$ is the tangent of the law. The column
$\alpha = 0$ vanishes, except for $S_{r0} = \sigma_{\theta\theta} / r$
in axisymmetry, as follows from Eq. {eq}`wf-axisymmetric`. Thus the
consistent tangent of a law, e.g. that of Eq. {eq}`pl-tangent`, enters
the matrix $\mathbf{K}$ directly. As a result, Newton's method converges
quadratically.

The discretized form of Eq. {eq}`wf-virtual-work` is a system of
ordinary differential equations in time. In fempy, the terms linear in
the velocity are collected in the damping matrix $\mathbf{C}$, and the
system is given by:

$$
\mathbf{M} \, \ddot{\mathbf{u}} + \mathbf{C} \, \dot{\mathbf{u}} + \mathbf{f}_{int}(\mathbf{u}) = \mathbf{f}_{ext}(t),
\qquad
M_{aibj} = \delta_{ij} \int_\Omega \rho \, N_a N_b \, dV,
$$ (wf-semidiscrete)

where $\mathbf{u}$ denotes now the vector of the degrees of freedom. The
damping matrix is the sum of the following contributions:

$$
\mathbf{C} = \alpha_R \, \mathbf{M} + \beta_R \, \mathbf{K}_0 + \mathbf{C}_{KV} + \mathbf{C}_\Gamma.
$$ (wf-damping)

The first two terms are the Rayleigh damping with the coefficients
$\alpha_R$ and $\beta_R$, where $\mathbf{K}_0$ is the tangent at
$\mathbf{u} = \mathbf{0}$ in the initial state. This damping has no
counterpart in Eq. {eq}`wf-virtual-work`, and it is added to the
discretized equations only. The matrix $\mathbf{C}_{KV}$ follows from
the viscous stress of the Kelvin-Voigt dashpots in Eq.
{eq}`wf-virtual-work`, whose virtual work is given by Eq.
{eq}`ve-damping`. The matrix $\mathbf{C}_\Gamma$ is that of the dashpots
on the boundary ({class}`~fempy.model.Dashpot`). These dashpots resist
the velocity by the traction $-c_n (\dot{\mathbf{u}} \cdot \mathbf{n})
\, \mathbf{n} - c_t \left( \dot{\mathbf{u}} - (\dot{\mathbf{u}} \cdot
\mathbf{n}) \, \mathbf{n} \right)$, with the coefficients $c_n$ and
$c_t$ per unit area, and they form, for example, an absorbing boundary
({func}`~fempy.model.absorbing`). For the fields of diffusion, the same
matrix holds the capacity term of [Diffusion and
storage](../laws/diffusion.md#capacity-and-storage). The damping matrix
is given by {meth}`Model.damping <fempy.model.Model.damping>`.

The internal forces $\mathbf{f}_{int}$ are the residual of Eq.
{eq}`wf-residual` for the laws of the materials, without the viscous
stress of the Kelvin-Voigt dashpots, and they also depend on the state
at $t_n$. The external forces $\mathbf{f}_{ext}$ are the loads, scaled
in time by their amplitudes ({func}`~fempy.model.amplitude`). The
difference $\mathbf{f}_{int} - \mathbf{f}_{ext}$ is given by
{meth}`Model.residual <fempy.model.Model.residual>`, together with
$\mathbf{K}$ by {meth}`Model.system <fempy.model.Model.system>`, and
$\mathbf{M}$ is given by {meth}`Model.mass <fempy.model.Model.mass>`. In
a quasi-static analysis the inertia term vanishes. However, the damping
term remains, and it gives creep. In equilibrium at rest, i.e. with
$\ddot{\mathbf{u}} = \dot{\mathbf{u}} = \mathbf{0}$, the residual is
equal to zero at the free degrees of freedom. At the prescribed ones,
which are set by {class}`~fempy.constraints.Dirichlet`, it is equal to
the support reactions.

The symbols of this section correspond to fempy as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbf{b}$, $\bar{\mathbf{t}}$ | `Load(d, b)`, `Load(where, t_bar)` | a body force on the model's domain `d`, a traction on a boundary |
| $\rho \mathbf{g}$ | `Gravity(g)` | the weight, with the density `rho` of the materials |
| $\alpha_R$, $\beta_R$ | `Model(..., rayleigh=(alpha, beta))` | the coefficients of the Rayleigh damping |
| $c_n$, $c_t$ | `Dashpot(where, normal, tangential)` | the dashpots on a boundary |
| $\mathcal{W}$, $\psi$ | `weak(f)`, `energy(psi)` | the kernels of an integrand and of an energy density |
| $\chi$ | `d.with_measure(thickness=...)`, `area=...`, `axisymmetric=True` | the measure of the domain |
| $N_a$, $\partial N_a / \partial \boldsymbol{\xi}$ | `d.etype(xi)`, `d.etype.d(xi)` | the shape functions of the elements of `d` |
| $\mathbf{z}$ | `u`, `gu` of the integrand | the value and the gradient of the unknown at a point |
| $\mathbf{f}_{int} - \mathbf{f}_{ext}$, $\mathbf{K}$, $\mathbf{M}$ | `model.residual(u, state, t)`, `model.system(u, state, f_ext)`, `model.mass()` | the vectors and the matrices of a model |

## Elements

The lines, the quadrilaterals and the hexahedra are defined on the
reference domain $[-1, 1]^{d_e}$, where $d_e$ is the dimension of the
element. The triangles and the tetrahedra are defined on the simplex
spanned by the origin and the unit vectors. The nodes are numbered as in
gmsh, i.e. the corners first, then the nodes on the edges, on the faces
and inside. The available elements are listed below by their shape and
their *order* $p$:

| shape | $p = 1$ | $p = 2$ | $p = 3$ |
|---|---|---|---|
| line | line2 | line3 | line4 |
| triangle | tria3 | tria6 | tria10 |
| quadrilateral | quad4 | quad8, quad9 | |
| tetrahedron | tetr4 | tetr10 | tetr20 |
| hexahedron | hexa8 | hexa20, hexa27 | |

On the reference element, the shape functions of the order $p$ reproduce
exactly all the polynomials of the degree $p$. The quadrilaterals and
the hexahedra of the Lagrange family, i.e. quad4, quad9, hexa8 and
hexa27, reproduce in addition all the products of such polynomials in
the separate coordinates, e.g. $\xi^2 \eta^2$ in quad9 with the local
coordinates $\boldsymbol{\xi} = (\xi, \eta)$. The *serendipity* elements
quad8 and hexa20 have no nodes inside, and they reproduce only some of
these products. Moreover, since the elements are isoparametric, every
element reproduces exactly a linear function of the global coordinates,
also when it is distorted. The shape of the elements, their nodes, their
faces and their quadrature are listed in {mod}`fempy.elements`.

The order of the elements determines the rate of convergence. Let $h$
denote the size of the elements. For a smooth solution, the error of the
values then decreases as $h^{p+1}$, and the error of the gradients, e.g.
of the strains, decreases as $h^p${footcite:p}`zienkiewicz2013`. It
should be noted that the error in the energy norm of Eq.
{eq}`eq-energy-norm` is of the same order as that of the gradients. In
addition, the elements pass the *patch
test*{footcite:p}`zienkiewicz2013`, i.e. a patch of distorted elements
reproduces exactly a uniform strain. However, on tetrahedra of the
orders two and three this holds for straight sides only. The default
rules of tetr10 and tetr20 do not integrate exactly the gradients of the
shape functions of curved elements.

Some problems need two fields of different orders, e.g. the displacement
and the pressure of a nearly incompressible material.
{meth}`Domain.linear <fempy.domain.Domain.linear>` gives the elements of
the order one on the corner nodes of a mesh of the order two. Both
meshes have the same Gauss points, so that the fields of both are
combined in one integral. In particular, the quadratic displacement and
the linear pressure form the Taylor-Hood
elements{footcite:p}`taylor1973`. These elements satisfy the inf-sup
condition{footcite:p}`zienkiewicz2013`, and therefore they do not lock
in the incompressible limit.

## Quadrature

The integrals over each element are transformed to the reference element
and replaced by weighted sums over the *Gauss points*
$\boldsymbol{\xi}_g$ with the weights $w_g$. As in fempy, the points of
all the rules are called Gauss points here. The integral of a function
$f$ over the domain is thus given by:

$$
\int_\Omega f \, dV \approx \sum_g f(\mathbf{x}_g) \, dv_g,
\qquad
dv_g = w_g \, \det \mathbf{J}(\boldsymbol{\xi}_g) \, \chi(\boldsymbol{\xi}_g),
$$ (wf-quadrature)

where $dv_g$ is the volume represented by the point $g$
({attr}`Domain.dv <fempy.domain.Domain.dv>`). The internal variables of
the laws are stored at the same points. Thus the stresses and the state
of a model are fields at the Gauss points.

A rule is described by its *degree*, i.e. the degree of the polynomials
which it integrates exactly. On lines, quadrilaterals and hexahedra, the
rules are tensor products of the Gauss-Legendre rule. With $n$ points in
each direction, they integrate exactly the polynomials of the degree
$2n - 1$ in each coordinate. On triangles and tetrahedra, the degree
refers to the whole polynomial. Up to the degree 5, symmetric rules are
used. These are rules of one point (degree 1), of three or four points
(degree 2), and of seven points on the triangle (degree 5, Radon's
rule{footcite:p}`radon1948`) or fourteen points on the tetrahedron
(degree 5). Above the degree 5, the Gauss rule of the cube is collapsed
onto the simplex by the transformation of Duffy{footcite:p}`duffy1982`.
The rules are provided by {mod}`fempy.quadrature`, and another degree is
chosen by {meth}`Domain.with_quadrature
<fempy.domain.Domain.with_quadrature>`.

The default rule of each element integrates exactly the products $\nabla
N_a \cdot \nabla N_b$ where the Jacobian is constant, e.g. on a triangle
with straight sides or on a parallelogram. Thus the stiffness of a
linear material is exact on such elements. For example, quad4 has two
points in each direction, and tria6 has three points. The stiffness of a
distorted element is a rational function of $\boldsymbol{\xi}$. It is
therefore integrated only approximately, and the error of the
integration decreases as the mesh is refined.

### Reduced integration

The quadrilaterals and the hexahedra also have versions with reduced
integration, which are named with the letter "r", e.g. quad8r. They use
$n = p$ points in each direction instead of $p + 1$. Such elements are
cheaper. Moreover, they reduce the locking of nearly incompressible
materials and of bending{footcite:p}`zienkiewicz2013`. For this reason,
the examples of the footing and of the slope use quad8r. At the
collapse, the plastic flow constrains the volumetric strain, as
incompressibility does, and the elements with full integration may
lock{footcite:p}`nagtegaal1974`.

However, a rule with too few points leaves *modes of zero energy*, i.e.
displacements with no strain at any Gauss point. The stiffness of an
element is a sum of the contributions of its $n_g$ points. Each of these
contributions has a rank of at most $n_\varepsilon$, the number of the
independent strain components, i.e. 3 in a plane and 6 in space. Thus
the number $n_0$ of the modes of zero energy, other than the $n_r$
rigid-body motions, satisfies the following condition:

$$
n_0 \ge n_e k - n_r - n_g \, n_\varepsilon,
$$ (wf-zero-modes)

where $n_e k$ is the number of the degrees of freedom of the element.
For the reduced elements of fempy, the equality holds, as follows:

| element | quad4r | quad8r | quad9r | hexa8r | hexa20r | hexa27r |
|---|---|---|---|---|---|---|
| Gauss points $n_g$ | 1 | 4 | 4 | 1 | 8 | 8 |
| modes $n_0$ of one element | 2 | 1 | 3 | 12 | 6 | 27 |
| modes in a mesh | yes | no | yes | yes | no | yes |

The modes of quad8r and hexa20r are not compatible between neighbouring
elements. Therefore a mesh of two or more elements of quad8r has no
modes of zero energy. The same holds for hexa20r if the mesh has at
least two elements in two of its directions, but a single row of such
elements keeps some of the modes. In contrast, the modes of quad4r,
quad9r, hexa8r and hexa27r, known as *hourglass* modes, persist in a
mesh. They are usually suppressed by a
stabilization{footcite:p}`flanagan1981`, which is not provided in fempy.
The lines, the triangles and the tetrahedra have no reduced versions.
With straight sides, their stiffness is a polynomial, which the default
rules integrate exactly. A lower rule would leave modes of zero energy,
e.g. one point in tria6 or tetr10.

### Terms without derivatives

The terms without derivatives are products of the shape functions
themselves. Examples are the mass of Eq. {eq}`wf-semidiscrete`, the
capacity, the loads given at the nodes, the springs and the convection.
On elements of the order $p$, such products are of the degree $2p$. The
default rules integrate them exactly on quadrilaterals and hexahedra.
However, they do not integrate them exactly on lines, triangles and
tetrahedra, nor on the faces of quad4, quad8 and quad9. For example, let
$A$ denote the area of a triangle of tria3. One point then gives the
mass $\rho A / 9$ at all the entries of the element matrix, and the mass
matrix of a mesh may be singular. The exact matrix is given by:

$$
M_{ab} = \frac{\rho A}{12} \left( 1 + \delta_{ab} \right),
$$ (wf-mass-tria3)

A model therefore integrates these terms on a rule of their own. The
degree $q$ of this rule is given by:

$$
q = 2p + \begin{cases}
1 & \text{for an axisymmetric body}, \\
p & \text{for a measure given at the nodes}, \\
0 & \text{otherwise},
\end{cases}
$$ (wf-mass-degree)

where the additional terms account for the radius in $\chi = 2 \pi r$
and for the interpolated thickness or cross-section, respectively. The
rule is used where the default rule of the elements is of a lower
degree. It applies to the mass and the body forces of the density, the
capacity, the values of the loads, the dashpots, the springs, the
convection, the reactions and the radiation. The stiffness and the laws
of the materials, with their state, stay at the Gauss points of the
elements. A term whose coefficient is given at these Gauss points, e.g.
a state entry of another physics, also stays on their rule. Apart from
the loads, a warning is then issued.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\partial\Omega$ | boundary of the domain | {attr}`Domain.boundary <fempy.domain.Domain.boundary>` |
| $\mathbf{b}$ | body force per unit volume | `f` of {class}`~fempy.model.Load` on a domain |
| $\rho$ | density | `rho` of {class}`~fempy.materials.Material` |
| $\Gamma_u$, $\Gamma_t$ | parts of the boundary with a prescribed displacement and with a prescribed traction | `nodes` of {class}`~fempy.constraints.Dirichlet`, `where` of {class}`~fempy.model.Load` |
| $\bar{\mathbf{t}}$ | prescribed traction | `f` of {class}`~fempy.model.Load` on a boundary |
| $\dot{\mathbf{u}}$, $\ddot{\mathbf{u}}$ | velocity and acceleration | `v`, `a` of {class}`~fempy.analysis.Analysis` |
| $\bar{\mathbf{u}}$ | prescribed displacement | `value` of {class}`~fempy.constraints.Dirichlet` |
| $\mathbf{v}$ | test function | `v`, `gv` of the integrand of {func}`~fempy.assembly.weak` |
| $dV$, $dA$ | elements of the volume and of the area of the body | |
| $\boldsymbol{\varepsilon}(\mathbf{v})$ | strain of the test function | |
| $\mathbb{D}$ | viscosity of a Kelvin-Voigt dashpot | `D` of {class}`~fempy.materials.KelvinVoigt` |
| $\dot{\boldsymbol{\varepsilon}}$ | strain rate | result `"strain_rate"` of an analysis |
| $\mathbf{f}$ | value of a load, e.g. a body force, a traction or a source | `f` of {class}`~fempy.model.Load` |
| $\mathbf{F}$ | value of a load conjugate to the gradient | `F` of {class}`~fempy.model.Load` |
| $\boldsymbol{\sigma}_0$ | initial stress | `sigma0` of {class}`~fempy.coupling.InitialStress` |
| $\mathbf{g}$ | acceleration of gravity | `g` of {class}`~fempy.model.Gravity` |
| $\mathbf{a}$ | acceleration of a frame | `a` of {class}`~fempy.model.Acceleration` |
| $\mathcal{W}$ | integrand of a weak form, Eq. {eq}`wf-general` | `f` of {func}`~fempy.assembly.weak` |
| $\psi$ | energy density | `psi` of {func}`~fempy.assembly.energy` |
| $\chi$ | measure of the domain, Eq. {eq}`wf-measure` | {attr}`Domain.measure <fempy.domain.Domain.measure>`, {meth}`Domain.with_measure <fempy.domain.Domain.with_measure>` |
| $d\Omega$ | element of the length, area or volume of the mesh | |
| $r$, $z$ | radial and axial coordinates of an axisymmetric body | |
| $\varepsilon_{\theta\theta}$, $\sigma_{\theta\theta}$ | hoop strain and hoop stress | |
| $u_r$, $v_r$ | radial components of the displacement and of the test function | |
| $i$, $j$ | indices of the components | |
| $a$, $b$ | indices of the nodes | |
| $\mathbf{u}_a$, $u_{ai}$ | values of the unknown at the node $a$, and of its component $i$ | |
| $n_e$ | number of the nodes of an element | `nnode` of {class}`~fempy.elements.Element` |
| $N_a$ | shape function of the node $a$ | {class}`~fempy.elements.Element` called at a point, {meth}`Element.d <fempy.elements.Element.d>` |
| $\boldsymbol{\xi}$ | local coordinates of the reference element | |
| $\mathbf{J}$ | Jacobian of the mapping of the reference element, Eq. {eq}`wf-jacobian` | {meth}`~fempy.elements.Element.jac` |
| $\nabla N_a$ | gradient of the shape function of the node $a$ | {meth}`~fempy.elements.Element.gnk` |
| $d\boldsymbol{\xi}$ | element of the length, area or volume of the reference element | |
| $k$ | number of the components of the unknown | |
| $\mathbf{z}$ | value and gradient of the unknown at a point, $[\mathbf{u}, \nabla \mathbf{u}]$ | `u`, `gu` of the integrand of {func}`~fempy.assembly.weak` |
| $d$ | dimension of the space | `ndime` of {class}`~fempy.domain.Domain` |
| $\alpha$, $\beta$ | indices of the columns of $\mathbf{z}$, 0 for the value and $1, \dots, d$ for the derivatives | |
| $\boldsymbol{\zeta}$ | value and gradient of the test function, $[\mathbf{v}, \nabla \mathbf{v}]$ | `v`, `gv` of the integrand of {func}`~fempy.assembly.weak` |
| $\mathbf{S}$ | derivative of the integrand with respect to $\boldsymbol{\zeta}$ | |
| $\boldsymbol{\varphi}_a$ | shape function of the node $a$ with its gradient, $[N_a, \nabla N_a]$ | |
| $\mathbf{e}_i$ | unit vector of the component $i$ | |
| $\delta_{ij}$ | Kronecker delta, the components of $\mathbf{I}$ | {func}`T.eye <fempy.tensor.eye>` |
| $r_{ai}$ | residual of the component $i$ at the node $a$, Eq. {eq}`wf-residual` | {func}`~fempy.assembly.residual` |
| $g$ | index of a Gauss point, and as a subscript the value at it | |
| $dv_g$ | weight of the integration at a Gauss point, Eq. {eq}`wf-quadrature` | {attr}`Domain.dv <fempy.domain.Domain.dv>` |
| $\boldsymbol{\xi}_g$ | local coordinates of a Gauss point | `gcoors` of {class}`~fempy.elements.Element` |
| $K_{aibj}$, $\mathbf{K}$ | tangent, Eq. {eq}`wf-tangent` | {func}`~fempy.assembly.tangent`, {meth}`Model.system <fempy.model.Model.system>` |
| $\mathbf{H}$ | derivative of $\mathbf{S}$ with respect to $\mathbf{z}$ | |
| $\mathbf{C}$ | damping matrix, Eq. {eq}`wf-damping` | {meth}`Model.damping <fempy.model.Model.damping>` |
| $\mathbf{M}$, $M_{aibj}$, $M_{ab}$ | mass matrix, Eq. {eq}`wf-semidiscrete` | {meth}`Model.mass <fempy.model.Model.mass>` |
| $\mathbf{f}_{int}$, $\mathbf{f}_{ext}$ | internal and external forces | {meth}`Model.residual <fempy.model.Model.residual>`, `f` of {meth}`Model.system <fempy.model.Model.system>` |
| $\alpha_R$, $\beta_R$ | coefficients of the Rayleigh damping | `rayleigh=(alpha, beta)` of {class}`~fempy.model.Model` |
| $\mathbf{K}_0$ | tangent at $\mathbf{u} = \mathbf{0}$ in the initial state | |
| $\mathbf{C}_{KV}$ | damping matrix of the Kelvin-Voigt dashpots | |
| $\mathbf{C}_\Gamma$ | damping matrix of the dashpots on the boundary | `dampers` of {class}`~fempy.model.Model` |
| $c_n$, $c_t$ | normal and tangential coefficients of the dashpots per unit area | `normal`, `tangential` of {class}`~fempy.model.Dashpot` |
| $d_e$ | dimension of the element | `ndime` of {class}`~fempy.elements.Element`, `nedim` of {class}`~fempy.domain.Domain` |
| $p$ | order of the elements | `order` of {class}`~fempy.elements.Element` |
| $\xi$, $\eta$ | components of $\boldsymbol{\xi}$ | |
| $h$ | size of the elements | |
| $w_g$ | weight of a Gauss point on the reference element | `gweights` of {class}`~fempy.elements.Element` |
| $n$ | number of the Gauss points in each direction | |
| $n_g$ | number of the Gauss points of an element | `ngauss` of {class}`~fempy.elements.Element` |
| $n_\varepsilon$ | number of the independent strain components | |
| $n_r$ | number of the rigid-body motions | |
| $n_0$ | number of the modes of zero energy, Eq. {eq}`wf-zero-modes` | |
| $A$ | area of a triangle | |
| $q$ | degree of the rule of the terms without derivatives, Eq. {eq}`wf-mass-degree` | |

## Verification

The discretization is verified by the following tests:

- In `fempy/tests/test_elements.py`, every element is shown to reproduce
  the polynomials of its order. Moreover, the nodes are checked against
  the order of gmsh, and the Jacobians and the normals are checked on
  the reference elements and on elements of fewer dimensions than the
  space.
- In `fempy/tests/test_quadrature.py`, every rule is shown to integrate
  exactly the polynomials up to its degree. This includes the symmetric
  and the collapsed rules on the simplices.
- In `fempy/tests/test_assembly.py`, meshes of quad4, tria3 and hexa8
  pass the patch test, and the tangent is compared with the derivative
  of the whole residual. The two methods of differentiation give the
  same results. A mesh above the size of a chunk is assembled in chunks
  with the same residual and tangent as at once, and a reverse pass
  through the assembly keeps the inputs of the elements, but not the
  basis at their Gauss points. In addition, Poisson's equation is solved
  on refined meshes. The error of the values then decreases as $h^2$ for
  tria3 and quad4 and as $h^3$ for tria6 and quad9.
- In `fempy/tests/test_exact_rule.py`, the products of the shape
  functions are shown to be integrated exactly by the rule of the degree
  $2p$. The mass of tria3 is compared with Eq. {eq}`wf-mass-tria3`, and
  the mass matrices of meshes of lines, simplices and quad8r are shown
  to be regular.
- In `fempy/tests/test_measure.py`, a tapered fin and a bar of variable
  cross-section are compared with their closed-form solutions. In
  addition, the derivatives with respect to the thickness are checked,
  and the axisymmetric measure is tested with a kernel defined by the
  user.
- In `fempy/tests/test_taylor_hood.py`, the linear elements of quadratic
  meshes are checked. Moreover, a footing on an undrained soil is
  computed. The load converges on a coarse mesh with the Taylor-Hood
  elements, but not with fields of equal orders.

The discretization is also used in the following examples:

- {doc}`/examples/cantilever` uses quad9 elements, since a mesh of quad4
  locks in bending. Its deflection is compared with Timoshenko's beam
  theory.
- {doc}`/examples/footing` and {doc}`/examples/slope` use quad8r
  elements to compute the collapse loads of plastic materials.
- {doc}`/examples/large_deflection` and {doc}`/examples/minimal_surface`
  define their problems by an energy density.
- {doc}`/examples/fwd` and {doc}`/examples/pumping_test` present
  axisymmetric models of a pavement and of an aquifer.

## References

```{footbibliography}
```
