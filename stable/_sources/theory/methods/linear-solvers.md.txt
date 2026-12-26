# Linear solvers

Each iteration of Newton's method, Eq. {eq}`ns-newton`, solves a system
of linear equations with the tangent matrix, and so does each step
solved by a single solve (see [Ways of solving a
step](nonlinear-solution.md#ways-of-solving-a-step)). The derivatives of
a solution with respect to its parameters need solves with the same
matrix as well. These systems are large and sparse, and in large
three-dimensional problems they usually take most of the time of an
analysis. In fempy, they are solved by one of several linear solvers,
chosen by the option `solver` of a model, an analysis,
{func}`~fempy.solvers.newton` or {func}`~fempy.solvers.solve`:

| Name | Object | Device | Method |
|---|---|---|---|
| `"auto"` | -- | CPU | `"pardiso"` if pypardiso is installed, otherwise `"scipy"` |
| `"pardiso"` | {class}`~fempy.solvers.Pardiso` | CPU | PARDISO of Intel MKL, direct, multithreaded |
| `"scipy"` | {class}`~fempy.solvers.SuperLU` | CPU | SuperLU of SciPy, direct |
| `"cudss"` | {class}`~fempy.solvers.CuDSS` | GPU | cuDSS of NVIDIA, direct |
| `"amg"` | {class}`~fempy.solvers.AMG` | CPU | CG or GMRES with the algebraic multigrid of pyamg |
| `"cg"` | {class}`~fempy.solvers.CG` | any | CG or BiCGSTAB in JAX, block Jacobi preconditioner |
| `"cg-amg"` | `CG(precond="amg")` | any | CG or BiCGSTAB in JAX, algebraic multigrid preconditioner |

A function `f(A, b)` of a SciPy sparse matrix `A`, which returns the
solution, is accepted as a solver too. In what follows, the linear
system is defined first, together with its reduction to the free degrees
of freedom. Then the direct solvers are described, i.e. their scaling,
the reuse of their factorizations and the detection of singular
matrices. Next, the iterative solvers are presented, i.e. the Krylov
methods and the algebraic multigrid. Finally, the solution of several
right-hand sides, the derivatives of the solution and the choice of the
solver are discussed. The notation follows [Notation and
conventions](../notation.md).

## The linear system

Let us write the system of an iteration as $\mathbf{K} \,
\Delta\mathbf{u} = \mathbf{b}$, where $\mathbf{b} = -\mathbf{r}$ is the
right-hand side. With the free degrees of freedom $f$ and the prescribed
ones $p$, as in [Newton's method](nonlinear-solution.md#newtons-method),
the system to be solved reads:

$$
\mathbf{K}_{ff} \, \Delta\mathbf{u}_f = \mathbf{b}_f - \mathbf{K}_{fp} \, \Delta\bar{\mathbf{u}}_p,
$$ (ls-system)

where $\Delta\bar{\mathbf{u}}_p$ is the given change of the prescribed
values. In Newton's method, it vanishes in all the iterations but the
first one of a step, Eq. {eq}`ns-lift`. The rows of $\mathbf{K}$ without
entries, i.e. those of the nodes which no element uses, are treated as
prescribed, with zero values. Several right-hand sides may be given at
once, as the columns of a matrix, and they are then solved together, as
described below.

The matrix is assembled by blocks of $k \times k$ entries, one for each
pair of nodes which share an element, where $k$ is the number of the
components of the field. The component $i$ of the node $a$ is the degree
of freedom $a k + i$. The matrix $\mathbf{K}_{ff}$ is taken from these
blocks directly, without the full sparse matrix, by a map of the entries
of the free rows and columns. This map depends only on the pattern and
on the free degrees of freedom, and it is kept as long as they stay the
same.

The ties of the constraints, e.g. the periodic boundary conditions,
relate the degrees of freedom linearly, $\Delta\mathbf{u} = \mathbf{T}
\, \Delta\tilde{\mathbf{u}}$, where $\Delta\tilde{\mathbf{u}}$ are the
independent ones. The system is then reduced to:

$$
\tilde{\mathbf{K}} \, \Delta\tilde{\mathbf{u}} = \mathbf{T}^T \mathbf{b},
\qquad
\tilde{K}_{ij} = \sum_{m, n} T_{mi} \, K_{mn} \, T_{nj},
$$ (ls-tied)

on its free degrees of freedom. Each entry of the reduced matrix is thus
a weighted sum of the entries of the blocks. The weights and the
structure of $\tilde{\mathbf{K}}$ are computed once for the pattern, the
ties and the free degrees of freedom, and in each iteration only the
sums of the new values are taken. The structure is symbolic, i.e. it
keeps the entries which cancel. It is therefore symmetric for a
symmetric $\mathbf{K}$, and it is the same in all the iterations.

The Lagrange multipliers and the macroscopic unknowns of the constraints
add rows and columns to the system. Its matrix is then bordered:

$$
\begin{bmatrix} \tilde{\mathbf{K}} & \mathbf{K}_{uw} \\ \mathbf{K}_{wu} & \mathbf{K}_{ww} \end{bmatrix}
\begin{bmatrix} \Delta\tilde{\mathbf{u}} \\ \mathbf{w} \end{bmatrix}
=
\begin{bmatrix} \tilde{\mathbf{b}} \\ \mathbf{b}_w \end{bmatrix},
$$ (ls-border)

where $\mathbf{w}$ collects the extra unknowns, $\mathbf{b}_w$ is the
right-hand side of their rows, and $\tilde{\mathbf{b}} = \mathbf{T}^T
\mathbf{b}$. The blocks $\mathbf{K}_{uw}$, $\mathbf{K}_{wu}$ and
$\mathbf{K}_{ww}$ are dense, with as many columns or rows as there are
extra unknowns. The direct solvers factorize the bordered matrix as a
whole. Its structure is built once and kept, so that its ordering is
computed once, and the matrix is symmetric whenever $\mathbf{K}$ is and
$\mathbf{K}_{wu} = \mathbf{K}_{uw}^T$. The iterative solvers, on the
other hand, solve it by the Schur complement:

$$
\begin{aligned}
\tilde{\mathbf{K}} \, [\mathbf{y}_0, \, \mathbf{Y}] &= [\tilde{\mathbf{b}}, \, \mathbf{K}_{uw}], \\
(\mathbf{K}_{ww} - \mathbf{K}_{wu} \, \mathbf{Y}) \, \mathbf{w} &= \mathbf{b}_w - \mathbf{K}_{wu} \, \mathbf{y}_0,
\qquad
\Delta\tilde{\mathbf{u}} = \mathbf{y}_0 - \mathbf{Y} \, \mathbf{w},
\end{aligned}
$$ (ls-schur)

where the columns of $\mathbf{K}_{uw}$ are solved together with the
right-hand side. In exact arithmetic, the Schur complement needs a
nonsingular $\tilde{\mathbf{K}}$, whereas the bordered matrix as a whole
does not. Under the minimal kinematic boundary conditions of a cell, for
instance, $\tilde{\mathbf{K}}$ is singular, and only the constraints
remove its rigid-body modes. The derivatives of the solution, described
below, are nevertheless solved by the Schur complement. In a direct
solver, the zero pivots of $\tilde{\mathbf{K}}$ then become small ones,
perturbed by the solver or by round-off. The large components which
these give to $\mathbf{y}_0$ and $\mathbf{Y}$ along the rigid-body modes
cancel in $\Delta\tilde{\mathbf{u}}$, so that the derivatives remain
accurate.

## Direct solvers

The direct solvers factorize the matrix and then solve by the forward
and the backward substitution. In fempy, three of them are available:
PARDISO of Intel MKL{footcite:p}`schenk2004`, multithreaded on the CPU,
SuperLU of SciPy{footcite:p}`li2005`, single-threaded, and cuDSS of
NVIDIA, on the GPU. PARDISO is the default if pypardiso is installed,
and SuperLU otherwise. The default solves on the CPU, also when JAX
computes on a GPU. The option `solver="cudss"` solves on the GPU.
PARDISO and cuDSS factorize a symmetric matrix as symmetric indefinite,
$\mathbf{K} = \mathbf{L} \mathbf{D} \mathbf{L}^T$, with the pivoting of
Bunch and Kaufman{footcite:p}`bunch1977` in PARDISO. Only the upper
triangle of the matrix is then passed to the solver, and the
factorization takes about half of the work of the LU factorization of an
unsymmetric matrix. SuperLU factorizes all the matrices by LU.

The symmetry is detected for each new matrix. Since the rows of a
coupled system may be of very different units, the matrix is compared
with its transpose after the scaling described below:

$$
\max_{ij} |\hat{K}_{ij} - \hat{K}_{ji}| \le 10^{-12} \max_{ij} |\hat{K}_{ij}|,
$$ (ls-symmetry)

where $\hat{\mathbf{K}}$ is the scaled matrix of Eq. {eq}`ls-scaling`. A
test relative to the largest entry of the unscaled matrix would miss an
unsymmetric coupling in the rows of small units, e.g. of entries of the
order of $10^{-3}$ next to those of $10^{10}$. Only the upper triangle
would then be factorized, and the solution would be wrong by two orders
of magnitude.

### Scaling

Before the factorization, the matrix is scaled to a unit
diagonal{footcite:p}`vandersluis1969`:

$$
\begin{aligned}
\hat{\mathbf{K}} &= \mathbf{S} \, \mathbf{K} \, \mathbf{S},
\qquad
S_{ii} = |K_{ii}|^{-1/2}, \\
\hat{\mathbf{K}} \, \hat{\mathbf{v}} &= \mathbf{S} \, \mathbf{b},
\qquad
\mathbf{v} = \mathbf{S} \, \hat{\mathbf{v}},
\end{aligned}
$$ (ls-scaling)

where $\mathbf{S}$ is diagonal, and $\mathbf{v}$ is the solution of
$\mathbf{K} \, \mathbf{v} = \mathbf{b}$. A row without a diagonal entry,
e.g. that of a Lagrange multiplier, is scaled by its largest entry
instead. The scaling keeps the symmetry, and it makes the factorization
independent of the units. This matters for PARDISO in its symmetric
indefinite mode, which perturbs the small pivots instead of exchanging
them, since the perturbation acts on the absolute sizes of the pivots.
Let us consider two examples: the matrix of a transient Darcy flow in SI
units, whose entries are of the order of $10^{-16}$, and a symmetric
saddle point of two fields, whose rows are of the order of $10^{10}$ and
$10^{-16}$, as those of the displacements in Pa and of the Darcy flow in
m²/(Pa s). The relative errors of their solutions by PARDISO are as
follows:

| Matrix | Symmetric, unscaled | Symmetric, scaled | Unsymmetric, unscaled |
|---|---|---|---|
| Darcy flow | 0.93 | $5.0 \cdot 10^{-15}$ | $1.5 \cdot 10^{-14}$ |
| Saddle point | 0.86 | $7.2 \cdot 10^{-16}$ | $4.8 \cdot 10^{-16}$ |

Without the scaling, the symmetric factorization perturbs its pivots,
and the solution is wrong. The LU factorization, whose perturbation is
much smaller, is not affected. Moreover, the scaling weighs the rows of
different units alike in the norms of the residuals used below.

### Perturbed pivots

The perturbation of the pivots, of about $10^{-8}$ in the symmetric
indefinite mode of PARDISO, is exact enough for a stiffness matrix. It
is not so, however, for a singular matrix bordered by constraints, whose
bordered matrix is a saddle point. For instance, the homogenized
stiffness of a rectangular cell under the minimal kinematic boundary
conditions, obtained by the derivatives through Newton's method, then
differs from that of SuperLU by $1.1 \cdot 10^{-9}$ relative, and the
iterative refinement does not recover it. Therefore, when PARDISO
reports perturbed pivots of a symmetric matrix, the matrix is factorized
again as unsymmetric, i.e. by LU with a perturbation of about
$10^{-13}$, and so are the next matrices of the same structure. The
error above then drops to $8.3 \cdot 10^{-14}$. With `symmetric=True`,
the factorization stays symmetric. cuDSS factorizes a symmetric matrix
as $\mathbf{L} \mathbf{D} \mathbf{L}^T$ with pivoting, which solves such
saddle points as well. With `spd=True`, it uses the Cholesky
factorization, about 20% faster, and falls back to $\mathbf{L}
\mathbf{D} \mathbf{L}^T$ if the matrix is not positive definite.

### Kept factorizations

A direct solve consists of three phases: the fill-reducing ordering
together with the symbolic analysis, which depend on the sparsity
pattern only, the numerical factorization, and the solve itself. Each
phase is kept for the next solves as long as its input stays the same.
The analysis is thus kept while the type of the matrix and its pattern
stay, and the factorization while the matrix does. Moreover,
{func}`~fempy.solvers.newton` keeps one solver over its iterations, and
an {class}`~fempy.analysis.Analysis` keeps one over its steps. A linear
problem at a constant step is therefore factorized once for all its
steps. A direct solver given by its name, e.g. the default `"auto"`, is
kept as well, one per name. Separate calls of
{func}`~fempy.solvers.solve`, {func}`~fempy.solvers.newton` and
{meth}`Model.solve <fempy.model.Model.solve>` thus share its analysis
and its last factorization. {func}`~fempy.solvers.free_shared` releases
it. As an example, let us consider an elastic cube of $32^3$ and $40^3$
hexahedra of 8 nodes, clamped on one side. The times of its solves by
{func}`~fempy.solvers.solve`, i.e. together with the preparation of the
matrix by fempy, are as follows, in seconds, with PARDISO on 24 cores of
a Xeon Gold 5220R and cuDSS on a V100S GPU:

| Solver | Degrees of freedom | First matrix: analysis, factorization and solve | New values: factorization and solve | Same matrix: solve |
|---|---|---|---|---|
| PARDISO | 107 811 | 1.79 | 1.08 | 0.065 |
| PARDISO | 206 763 | 5.17 | 3.71 | 0.15 |
| cuDSS | 107 811 | 0.71 | 0.32 | 0.0074 |
| cuDSS | 206 763 | 1.47 | 0.73 | 0.013 |

The analysis takes from 30% to 55% of the first solve. A solve with the
kept factorization takes from 4% to 6% of a factorization with PARDISO,
and about 2% with cuDSS.

A matrix may also be equal to the factorized one up to round-off, e.g.
when the time step $\Delta t$ differs from the last one by an ulp. Such
a matrix is recognized by the entries of its scaled form:

$$
|\hat{K}_{ij} - \hat{K}^F_{ij}| \le 10^{-12},
$$ (ls-close)

where $\hat{\mathbf{K}}^F$ is the factorized matrix, and both matrices
are scaled by the $\mathbf{S}$ of the latter. The matrix is then solved
by the iterative refinement{footcite:p}`higham2002` with the kept
factorization $\mathbf{F}$:

$$
\mathbf{v}^0 = \mathbf{F}^{-1} \mathbf{b},
\qquad
\mathbf{v}^{j+1} = \mathbf{v}^j + \mathbf{F}^{-1} \big( \mathbf{b} - \mathbf{K} \, \mathbf{v}^j \big).
$$ (ls-refine)

The refinement stops when the residual is at the level of round-off,
i.e. below $10^{-13}$ of the right-hand side, or when a step no longer
halves it, with the norms taken after the scaling $\mathbf{S}$. If the
residual is then below $10^{-10}$ of the right-hand side, the solution
is accepted. Otherwise, the matrix is factorized. For the cube of $32^3$
elements, with its entries changed by $10^{-15}$ relative, the
refinement takes three solves with the kept factorization and reaches
the residual of $5 \cdot 10^{-13}$. It takes 0.41 s instead of the 1.08
s of a new factorization with PARDISO, and 0.26 s instead of 0.32 s with
cuDSS. Apart from this, PARDISO refines its own solutions after
perturbed pivots, and at each solve with the option `refine`.

cuDSS keeps the analyses and the factorizations of `keep` structures at
once. Alternating matrices, e.g. the bordered matrix of Newton's method
and the matrix of its tangent solves, are thus analysed once each. The
solver of `solver="cudss"` is a single object with `keep=2`, shared by
all the calls, whose memory on the GPU is released by
{func}`~fempy.solvers.free_shared`.

### Singular matrices

A direct solve of a singular matrix does not fail. Round-off leaves its
pivots finite, and the solution consists of finite, though meaningless,
numbers. In Newton's method, the force scale of Eq. {eq}`ns-scale` then
grows with them, and a body without supports could pass as solved. The
residual of each direct solve is therefore checked, and the matrix is
taken as singular if:

$$
\eta = \max_j \frac{\lVert \mathbf{S} \, (\mathbf{K} \, \mathbf{v}_j - \mathbf{b}_j) \rVert}{\lVert \mathbf{S} \, \mathbf{b}_j \rVert} > 10^{-4},
$$ (ls-singular)

where $j$ runs over the nonzero right-hand sides. In a valid system,
$\eta$ is round-off. Over the tests and the examples of fempy, it was at
most $5 \cdot 10^{-8}$, e.g. for the Taylor-Hood elements and for a
footing in the undrained limit, while it was between 0.1 and 3.5 for the
bodies without supports. As an example, let us consider a bar in heat
conduction without a prescribed temperature. A heat flux into one of its
ends gives $\eta = 0.99$ with PARDISO and $\eta = 0.76$ with SuperLU,
with temperatures of the order of $10^{11}$ and $10^{13}$, respectively.
The same flux into one end and out of the other one, which is balanced,
gives $\eta \approx 2 \cdot 10^{-15}$, i.e. a solution, one of many.

A singular matrix has the following consequences.
{func}`~fempy.solvers.solve` issues a `RuntimeWarning`. In Newton's
method, the {class}`~fempy.solvers.ConvergenceError` of the iterations
which do not converge tells how many of them had a singular tangent. In
a step solved by a single solve, i.e. in the ways "constant" and
"linear", a singular matrix raises the error at once, and the analysis
does not cut the step, since a shorter step would not help. Each matrix
is checked until it has solved a nonzero right-hand side, so that the
solves with its kept factorization cost no additional product. The
solves of the bordered systems are not checked, since the stiffness
matrix under the minimal kinematic boundary conditions is singular by
design. Neither are the solves traced by JAX, while the iterative
solvers warn when they do not converge.

## Iterative solvers

The iterative solvers need neither a factorization nor its fill. Thus
their memory and time grow about linearly with the size of the problem.
On the other hand, they need a nonsingular matrix, and the number of
their iterations depends on its conditioning and on the preconditioner.

### Krylov methods

The solver {class}`~fempy.solvers.CG` runs in JAX, on its device, e.g.
the GPU, so that the matrix, the right-hand sides and the solution stay
there. To keep the blocks of the nodes intact, the prescribed degrees of
freedom are not removed. Instead, their rows and columns are replaced by
those of the identity:

$$
\mathbf{A} \, \mathbf{v} = \mathbf{I}_f \, \mathbf{T}^T \mathbf{K} \, \mathbf{T} \, \mathbf{I}_f \, \mathbf{v} + (\mathbf{I} - \mathbf{I}_f) \, \mathbf{v},
$$ (ls-operator)

where $\mathbf{I}_f$ is the diagonal matrix with ones at the free
degrees of freedom and zeros elsewhere, and $\mathbf{T} = \mathbf{I}$
without ties. A symmetric matrix is solved by the preconditioned
conjugate gradients{footcite:p}`hestenes1952`, and an unsymmetric one by
BiCGSTAB{footcite:p}`vandervorst1992` with the preconditioner on the
right. The symmetry is detected by Eq. {eq}`ls-symmetry` on the blocks
of the matrix, unless the option `symmetric` gives it. Each right-hand
side is iterated until:

$$
\lVert \mathbf{b} - \mathbf{A} \, \mathbf{v} \rVert \le \text{tol} \, \lVert \mathbf{b} \rVert,
$$ (ls-krylov)

where `tol` is $10^{-10}$ by default, or the tolerance of the inexact
solves of Newton's method (see [Inexact
solves](nonlinear-solution.md#inexact-solves)). Several right-hand sides
are iterated together, with the products of $\mathbf{K}$ with all of
them at once. A right-hand side which has converged is frozen, while the
others go on. If a solve reaches `maxiter` iterations, a warning is
issued.

The default preconditioner is block Jacobi, i.e. the inverse of the
diagonal blocks of the nodes:

$$
\mathbf{D}_b^{-1} = \operatorname{diag}(\mathbf{A}_{11}, \dots, \mathbf{A}_{NN})^{-1},
$$ (ls-jacobi)

where $\mathbf{A}_{aa}$ is the $k \times k$ block of the node $a$, and
$N$ is the number of the nodes. It is cheap, but the number of
iterations grows with the mesh. The condition number of a stiffness
matrix grows as $h^{-2}$ with the size of the elements $h$, and the
number of the iterations of the conjugate gradients as its square
root{footcite:p}`saad2003`, i.e. as $h^{-1}$. It grows also with the
ill-conditioning of slender or nearly incompressible bodies. The
multigrid preconditioner, described below, avoids both.

The iterations update the residual by a recursion. This recursive
residual drifts from the true one, $\mathbf{b} - \mathbf{A} \,
\mathbf{v}$, when the preconditioner is not applied in exactly the same
way each time. This is the case for the multigrid cycle in single
precision, which XLA compiles differently in its two uses within an
iteration of BiCGSTAB. After the iterations, the true residual is
therefore computed, and a right-hand side which does not satisfy Eq.
{eq}`ls-krylov` is solved again for its
correction{footcite:p}`vandervorst2000`, up to three times and within
`maxiter` iterations in all. As an example, let us consider the
diffusion with an advection of the velocity 5 along $x$ in a unit square
of $64 \times 64$ and $128 \times 128$ cells of quadratic triangles,
solved by BiCGSTAB with the multigrid. A single pass stops at the true
residual of $1.0 \cdot 10^{-5}$ and $3.5 \cdot 10^{-5}$, respectively,
whereas the corrections reach $4.7 \cdot 10^{-11}$ and $8.7 \cdot
10^{-11}$, in 22 and 27 iterations in all instead of 17 and 21. The
conjugate gradients with a symmetric matrix did not drift in this way.

### Algebraic multigrid

The multigrid preconditioner of `CG(precond="amg")` and the solver
{class}`~fempy.solvers.AMG` use the smoothed
aggregation{footcite:p}`vanek1996`. Its coarse levels are built from the
matrix alone, i.e. without coarse meshes. It needs, however, the
near-nullspace of the operator, i.e. its modes of zero energy without
supports, which the coarse levels must represent. By default, these are
a constant for each component and, for a vector field with as many
components as the space has dimensions, i.e. for the displacements, the
infinitesimal rigid rotations about the centroid $\mathbf{x}_0$ of the
nodes:

$$
\mathbf{Z} = \big[ \mathbf{e}_1, \dots, \mathbf{e}_k, \; \mathbf{e}_m \times (\mathbf{x} - \mathbf{x}_0), \dots \big],
$$ (ls-modes)

evaluated at the nodes, where $\mathbf{e}_i$ are the unit base vectors.
The rotations are about $\mathbf{e}_m$, i.e. about $\mathbf{e}_3$ in 2D
and about $\mathbf{e}_1$, $\mathbf{e}_2$ and $\mathbf{e}_3$ in 3D. A
right-hand side given without its domain has the constants only. Missing
modes cost iterations, whereas wrong extra ones cost only the time of
the setup.

The levels are built as follows. First, the nodes are grouped into
aggregates of neighbours by the pattern of the matrix, i.e. the standard
aggregation with all the blocks taken as strong connections. The modes
restricted to each aggregate $J$ are orthonormalized, which gives the
tentative prolongator $\mathbf{P}_0$ and the modes of the coarse level:

$$
\mathbf{Z}_J = \mathbf{Q}_J \, \mathbf{U}_J,
\qquad
\mathbf{P}_0 \big|_J = \mathbf{Q}_J,
\qquad
\mathbf{Z}_c \big|_J = \mathbf{U}_J,
$$ (ls-tentative)

where $\mathbf{Z}_J$ holds the rows of $\mathbf{Z}$ at the aggregate,
factorized by QR into the orthonormal columns $\mathbf{Q}_J$ and the
upper triangular $\mathbf{U}_J$. Each aggregate thus becomes a coarse
node with as many degrees of freedom as there are modes. Then the
tentative prolongator is smoothed by one step of the damped Jacobi
iteration:

$$
\mathbf{P} = \left( \mathbf{I} - \frac{\omega}{\rho(\mathbf{D}_A^{-1} \mathbf{A})} \, \mathbf{D}_A^{-1} \mathbf{A} \right) \mathbf{P}_0,
\qquad
\omega = \frac{4}{3},
$$ (ls-prolongator)

where $\mathbf{D}_A$ is the diagonal of $\mathbf{A}$, and the spectral
radius $\rho$ is estimated by the power iteration. Finally, the operator
of the coarse level is given by the Galerkin product:

$$
\mathbf{A}_c = \mathbf{R} \, \mathbf{A} \, \mathbf{P},
$$ (ls-galerkin)

where the restriction $\mathbf{R} = \mathbf{P}^T$ for a symmetric
matrix. For an unsymmetric one, $\mathbf{R}$ is the transpose of the
prolongator smoothed with $\mathbf{A}^T$. The coarsening is repeated
until at most 10 nodes are left, or 10 levels are built. The coarsest
operator is replaced by its dense pseudo-inverse.

The preconditioner applies one V-cycle of the hierarchy. On each level,
the error is smoothed, the residual is restricted by $\mathbf{R}$ and
solved for on the coarser level, the correction is prolonged by
$\mathbf{P}$, and the error is smoothed again. In `CG(precond="amg")`,
the smoother is the Chebyshev iteration{footcite:p}`adams2003` with the
block Jacobi preconditioner of Eq. {eq}`ls-jacobi`. Its three steps
multiply the error by:

$$
\begin{gathered}
\frac{C_3\big( (\theta \, \mathbf{I} - \mathbf{D}_b^{-1} \mathbf{A}) / \delta \big)}{C_3(\theta / \delta)}, \\
\theta = \frac{\lambda_{max} + \lambda_{min}}{2},
\qquad
\delta = \frac{\lambda_{max} - \lambda_{min}}{2},
\end{gathered}
$$ (ls-chebyshev)

where $C_3$ is the Chebyshev polynomial of degree 3, and
$\lambda_{min} = \lambda_{max} / 30$. The smoother thus damps the upper
part of the spectrum of $\mathbf{D}_b^{-1} \mathbf{A}$, while the coarse
levels deal with the lower one. The largest eigenvalue $\lambda_{max}$
is estimated by the power iteration and increased by 20%, since an
underestimate would make the smoothing diverge, whereas an overestimate
only weakens it. Unlike the Gauss-Seidel smoothing, the Chebyshev one
needs only the products with the matrix, which run in parallel on the
GPU.

The hierarchy and the cycle are in single precision, except for the
coarsest inverse, while the Krylov iterations stay in double precision.
The setup is split into two parts. The first one depends on the pattern
only, i.e. the aggregation, the tentative prolongators and the
structures of the products of Eqs. {eq}`ls-prolongator` and
{eq}`ls-galerkin`. It is done on the host, by
pyamg{footcite:p}`bell2022` and, if installed, numba. The second part
computes the values on the device, in one compiled function. The
hierarchy is kept while the pattern, the free degrees of freedom and the
ties stay the same. Its finest level is always the current matrix, e.g.
that of the current Newton iteration, while its coarse levels are those
of the setup. It is set up again for the next solve when a solve fails,
or when the iterations per decade of the residual exceed `rebuild`
times, by default twice, those right after the setup.

The solver {class}`~fempy.solvers.AMG` uses the hierarchy of pyamg as it
is, in double precision on the CPU, with its own smoothing, by default
the symmetric block Gauss-Seidel. It is accelerated by CG for symmetric
matrices and by GMRES for the others, and it is set up again for each
matrix.

Let us consider again the cube clamped on one side, now loaded on the
opposite one, together with a slender cantilever 16 times longer than
its depth. The numbers of the iterations to the tolerance $10^{-10}$ are
as follows:

| Mesh | Degrees of freedom | CG, block Jacobi | CG, multigrid | AMG | AMG, translations only |
|---|---|---|---|---|---|
| $8^3$ | 2 187 | 79 | 14 | 12 | 21 |
| $16^3$ | 14 739 | 159 | 15 | 14 | 25 |
| $24^3$ | 46 875 | 239 | 16 | 15 | 30 |
| $32^3$ | 107 811 | 320 | 17 | 16 | 31 |
| $48 \times 3 \times 3$, cantilever | 2 352 | 256 | 21 | 21 | 77 |

With the block Jacobi preconditioner, the iterations grow in proportion
to the number of the elements along an edge, i.e. as $h^{-1}$. With the
multigrid, they stay almost constant. Without the rotations in the
near-nullspace, the multigrid needs about twice as many iterations, and
almost four times as many for the cantilever, whose bending consists of
nearly rigid rotations of its parts.

## Several right-hand sides

Several right-hand sides are solved together, e.g. the loads of several
load cases, the columns of Eq. {eq}`ls-schur`, or the directions of the
derivatives in the forward mode. The direct solvers factorize once for
all of them, AMG sets up its hierarchy once, and CG iterates them as a
block, with the products of the matrix with all of them at once. For the
cube of $32^3$ elements, eight right-hand sides with one factorization
take 1.3 s with PARDISO and 0.37 s with cuDSS, while eight
factorizations take 8.6 s and 2.8 s, respectively.

Many matrices of one pattern, e.g. the cells of an ensemble in
homogenization, or the members of a batch of {func}`jax.vmap`, are
solved together as well. cuDSS solves them as uniform batches: the
pattern is analysed once, and the matrices are factorized and solved
together on the GPU, in chunks of at most 40 million entries, which are
halved while the GPU runs out of memory. PARDISO and SuperLU solve the
members one by one, each with a solver of its own, so that its
factorization is kept for the derivatives. CG iterates all the members
in one loop, in which those that have converged wait for the slowest
one.

## Derivatives of the solution

The solution $\mathbf{v} = \mathbf{K}^{-1} \mathbf{b}$ of
{func}`~fempy.solvers.solve` is differentiable with respect to
$\mathbf{K}$, $\mathbf{b}$ and the prescribed values, in the forward and
the reverse mode of JAX, with any solver. Its tangent and its adjoint
follow from the differentiation of $\mathbf{K} \, \mathbf{v} =
\mathbf{b}${footcite:p}`giles2008`:

$$
\begin{aligned}
\mathrm{d}\mathbf{v} &= \mathbf{K}^{-1} \big( \mathrm{d}\mathbf{b} - \mathrm{d}\mathbf{K} \, \mathbf{v} \big), \\
\mathbf{K}^T \boldsymbol{\psi} &= \mathbf{v}^*,
\qquad
\mathbf{b}^* = \boldsymbol{\psi},
\qquad
\mathbf{K}^* = -\boldsymbol{\psi} \, \mathbf{v}^T,
\end{aligned}
$$ (ls-derivatives)

where the star denotes the derivative of a scalar function with respect
to the quantity, and $\boldsymbol{\psi}$ is the adjoint solution.
$\mathbf{K}^*$ is taken on the pattern of $\mathbf{K}$ only, i.e. on its
blocks, and both solves are restricted to the free degrees of freedom of
Eq. {eq}`ls-system`. A tangent or an adjoint is thus one more solve,
with $\mathbf{K}$ or $\mathbf{K}^T$, by the same solver, and all the
directions of the forward mode are solved together. The direct solvers
reuse the factorization of the solution. PARDISO and SuperLU do so by
their transposed solves, while cuDSS, which has none, factorizes the
transpose of an unsymmetric matrix apart, once per factorization. AMG
reuses its hierarchy and CG its preconditioner, except for the transpose
of an unsymmetric matrix, for which AMG sets up a new hierarchy and CG
uses block Jacobi. The solvers on the host then run as callbacks of JAX.

The derivatives through Newton's method need solves with the tangent at
the solution, while the kept factorization is that of the last iterate,
which differs from it only slightly. The tangent solves are therefore
refined with this factorization by Eq. {eq}`ls-refine`, with up to three
steps, and the matrix is factorized only if these do not suffice. For a
residual that is affine in the unknowns, solved in a single step by the
option `linear` of {func}`~fempy.solvers.newton`, the matrix of that
step is itself the tangent at the solution. The derivative rule then
takes this matrix from the solve instead of evaluating it again, and the
tangent solves use its factorization directly. The refinement is done
only with a factorization made by the same solution. That of another
problem, e.g. of the previous cell in a loop over an ensemble, would
stall the refinement.

## Choice of the solver

The direct solvers are the most robust. They solve indefinite and badly
conditioned matrices and the saddle points of the constraints to
round-off, and they detect singular matrices. Their time and memory,
however, grow faster than the size of the problem, due to the fill of
the factors. The iterative solvers grow about linearly, but they need a
nonsingular matrix, they solve it to their tolerance only, and their
iterations depend on its conditioning. The times of a whole solve of the
cube, from the assembled matrix and with a new solver, are as follows,
in seconds, on the CPU and the GPU given above:

| Degrees of freedom | PARDISO | cuDSS | AMG | CG, multigrid, CPU | CG, multigrid, GPU |
|---|---|---|---|---|---|
| 46 875 | 0.54 | 0.31 | 1.73 | 0.94 | 0.092 |
| 107 811 | 1.79 | 0.71 | 4.68 | 2.00 | 0.17 |
| 206 763 | 5.17 | 1.47 | 9.38 | 3.67 | 0.29 |

In this range, the time of PARDISO grows as $n^{1.5}$ with the number of
the degrees of freedom $n$, and that of AMG as $n^{1.15}$. On the CPU,
the conjugate gradients with the multigrid thus overtake PARDISO at
about 130 000 degrees of freedom, and AMG at about 580 000. At 556 000
degrees of freedom, they take 16 s and 31 s against the 29 s of PARDISO,
and at 824 000, the three take 19 s, 43 s and 66 s, respectively. At
about 200 000 degrees of freedom, cuDSS is more than three times faster
than PARDISO, and the conjugate gradients with the multigrid on the GPU
about eighteen times. The latter are thus the choice for large problems
which suit them, e.g. elasticity and diffusion, whereas the direct
solvers remain the default for the others, e.g. the saddle points of
mixed formulations and constraints. In a nonlinear analysis, moreover,
the kept factorizations and hierarchies change these proportions, as
described above.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\mathbf{K}$ | matrix of the system, e.g. the tangent | `K` of {func}`~fempy.solvers.solve` |
| $\Delta\mathbf{u}$ | change of the nodal unknowns in an iteration | `du` returned by {func}`~fempy.solvers.solve` |
| $\mathbf{b}$ | right-hand side | `-r` of {func}`~fempy.solvers.solve` |
| $\mathbf{r}$ | residual | `r` of {func}`~fempy.solvers.solve` |
| $f$, $p$ | free and prescribed degrees of freedom, as subscripts | `fixed` of {func}`~fempy.solvers.solve` for $p$ |
| $\Delta\bar{\mathbf{u}}_p$ | given change of the prescribed values | `du_fixed` of {func}`~fempy.solvers.solve` |
| $k$ | number of the components of the field, i.e. the size of the blocks | {attr}`Matrix.k <fempy.assembly.Matrix.k>` |
| $a$ | node, as an index | |
| $\mathbf{T}$ | matrix of the ties | {class}`~fempy.constraints.Tie` |
| $\Delta\tilde{\mathbf{u}}$ | change of the independent degrees of freedom | |
| $\tilde{\mathbf{K}}$ | matrix reduced by the ties, Eq. {eq}`ls-tied` | |
| $\mathbf{K}_{uw}$, $\mathbf{K}_{wu}$, $\mathbf{K}_{ww}$ | blocks of the bordered matrix, Eq. {eq}`ls-border` | |
| $\mathbf{w}$ | extra unknowns, i.e. the Lagrange multipliers and the macroscopic unknowns | {class}`~fempy.constraints.Lagrange`, {class}`~fempy.constraints.Macro` |
| $\tilde{\mathbf{b}}$, $\mathbf{b}_w$ | right-hand sides of the reduced rows and of the extra rows | |
| $\mathbf{y}_0$, $\mathbf{Y}$ | solutions for the right-hand side and for the columns of $\mathbf{K}_{uw}$, Eq. {eq}`ls-schur` | |
| $\mathbf{L}$, $\mathbf{D}$ | factors of the symmetric indefinite factorization | |
| $\hat{\mathbf{K}}$ | scaled matrix, Eq. {eq}`ls-scaling` | |
| $\mathbf{S}$ | diagonal scaling | |
| $\mathbf{v}$, $\hat{\mathbf{v}}$ | solution and scaled solution | the result of {func}`~fempy.solvers.solve` |
| $\hat{\mathbf{K}}^F$ | factorized matrix, scaled, Eq. {eq}`ls-close` | |
| $\mathbf{F}$ | kept factorization | |
| $\eta$ | relative residual of a direct solve, Eq. {eq}`ls-singular` | |
| $\mathbf{A}$ | matrix of an iterative solver or of a level of the multigrid | |
| $\mathbf{I}_f$ | diagonal matrix with ones at the free degrees of freedom | |
| $\text{tol}$ | tolerance of an iterative solver | `tol` of {class}`~fempy.solvers.CG` and {class}`~fempy.solvers.AMG` |
| $\mathbf{D}_b$ | block Jacobi diagonal, Eq. {eq}`ls-jacobi` | `precond="jacobi"` of {class}`~fempy.solvers.CG` |
| $\mathbf{A}_{aa}$ | diagonal block of the node $a$ | |
| $N$ | number of the nodes | |
| $h$ | size of the elements | |
| $\mathbf{x}_0$ | centroid of the nodes | |
| $\mathbf{Z}$ | near-nullspace modes, Eq. {eq}`ls-modes` | `nullspace` of {class}`~fempy.solvers.AMG` and {class}`~fempy.solvers.CG` |
| $\mathbf{e}_i$ | unit base vectors | |
| $J$ | aggregate of nodes | |
| $\mathbf{P}_0$ | tentative prolongator | |
| $\mathbf{Z}_J$, $\mathbf{Q}_J$, $\mathbf{U}_J$ | modes at an aggregate and their QR factors, Eq. {eq}`ls-tentative` | |
| $\mathbf{Z}_c$ | modes of the coarse level | |
| $\mathbf{P}$ | prolongator, Eq. {eq}`ls-prolongator` | |
| $\omega$ | weight of the Jacobi smoothing of the prolongator | `omega` of the option `smooth` of {class}`~fempy.solvers.CG` and {class}`~fempy.solvers.AMG` |
| $\rho$ | spectral radius | |
| $\mathbf{D}_A$ | diagonal of $\mathbf{A}$ | |
| $\mathbf{A}_c$ | operator of the coarse level, Eq. {eq}`ls-galerkin` | |
| $\mathbf{R}$ | restriction | |
| $C_3$ | Chebyshev polynomial of degree 3 | |
| $\theta$, $\delta$ | midpoint and half-width of the interval of the smoothed eigenvalues, Eq. {eq}`ls-chebyshev` | |
| $\lambda_{max}$, $\lambda_{min}$ | bounds of the smoothed eigenvalues of $\mathbf{D}_b^{-1} \mathbf{A}$ | |
| $\mathrm{d}(\cdot)$ | tangent, i.e. the derivative along a direction | {func}`jax.jvp` |
| $(\cdot)^*$ | adjoint, i.e. the derivative of a scalar function with respect to a quantity | {func}`jax.vjp` |
| $\boldsymbol{\psi}$ | adjoint solution, Eq. {eq}`ls-derivatives` | |
| $n$ | number of the degrees of freedom | |

## Verification

The linear solvers are verified by the tests in
`fempy/tests/test_solvers.py`, `fempy/tests/test_amg.py`,
`fempy/tests/test_cudss_batch.py` and `fempy/tests/test_assembly.py`. In
these tests, the following properties are checked:

- Every solver gives the solution of SuperLU, for a symmetric and an
  unsymmetric matrix, with and without prescribed values. Several
  right-hand sides, given as a list or as columns, agree with separate
  solves.
- The free part of the matrix taken from its blocks equals that of the
  full matrix, also for unsymmetric blocks.
- Separate solves by a solver's name analyse a pattern once and
  factorize only new values.
- The same matrix again is solved without a new analysis or
  factorization, a matrix equal up to round-off by the refinement with
  the kept factorization, and a changed one is factorized. The same
  holds for the transposed solves, and for the structures kept by cuDSS.
- The Darcy matrix in SI units and the saddle point of mixed units are
  solved to round-off by all the direct solvers, also by the kept
  factorization and transposed. An unsymmetric coupling in the rows of
  small units is detected as unsymmetric, also on the blocks of the
  matrix, as for CG.
- The homogenized stiffness under the minimal kinematic boundary
  conditions agrees with that of SuperLU within $10^{-12}$ after the
  fallback of PARDISO to LU, while the symmetric factorization errs by
  more than $10^{-11}$.
- A heat flux into a body without a prescribed temperature issues the
  warning at the line of the caller, while a balanced one gives a
  solution without it. Newton's method without supports fails with the
  hint, and a step solved by a single solve fails at once, without cuts.
  A check which passed is not repeated for the same matrix and
  reduction.
- The rigid modes are annihilated by the stiffness matrix, and they are
  all its zero-energy modes for fully integrated elements.
- Each level of the multigrid set up on the device is given by Eqs.
  {eq}`ls-prolongator` and {eq}`ls-galerkin` with the tentative
  prolongator of pyamg, and it has the size of the level of pyamg. The
  setups on the device and by pyamg solve alike.
- The rotations cut the iterations of 3D elasticity, and the multigrid
  at least halves those of the conjugate gradients. A slender cantilever
  is solved in fewer than 40 iterations. The hierarchy is kept over the
  Newton iterations and for the same pattern, and set up again for other
  free degrees of freedom.
- A Krylov solution whose residual has drifted is solved again for its
  correction until the true residual is within the tolerance.
- The derivatives of the solution with respect to the matrix, the load
  and the prescribed values agree with the finite differences, for every
  solver, in the forward and the reverse mode, also within
  {func}`jax.jit`. The tangent and the adjoint solves reuse the
  factorization of PARDISO.
- The uniform batches of cuDSS solve each matrix to the residual of
  $10^{-10}$ with one factorization, and the members of a batch of
  {func}`jax.vmap` agree with their separate solves, for the direct
  solvers and CG.

## References

```{footbibliography}
```
