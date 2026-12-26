# Constraints

The equations of a model are completed by its constraints. They
prescribe the values of the unknown, relate the values at different
nodes, enforce further equations or add unknowns of their own, e.g. the
macroscopic strain of a cell. The constraints are given by the option
`constraints` of a model, an analysis or {func}`~fempy.solvers.newton`,
or they are added to a model later by {meth}`Model.with_constraints
<fempy.model.Model.with_constraints>`. Each of them acts on the system
in one of three ways. The prescribed values and the ties are
*eliminated*, i.e. the system is reduced to the independent degrees of
freedom. The Lagrange multipliers and the macroscopic unknowns *border*
the system with rows and columns of their own. Finally, an energy of the
unknown and of a macroscopic gradient is *added* to that of the system.
After a solve, each constraint holds its results as attributes:

| Constraint | Acts by | Holds |
|---|---|---|
| {class}`~fempy.constraints.Dirichlet` | prescribed values, eliminated | `reaction` |
| {class}`~fempy.constraints.Tie`, {class}`~fempy.constraints.Periodic`, {class}`~fempy.constraints.Affine` | linear relations between nodes, eliminated | `lam` |
| {class}`~fempy.constraints.Lagrange` | equations $\mathbf{g}(\mathbf{u}) = \mathbf{0}$, bordered | `lam` |
| {class}`~fempy.constraints.Macro` | the macroscopic gradient of a cell, bordered | `grad`, `flux` |
| {class}`~fempy.constraints.MacroEnergy` | an energy of the unknown and of the macroscopic gradient, added | -- |
| {class}`~fempy.constraints.Minimal`, {class}`~fempy.constraints.Generalized` | conditions of a cell, made of the above | `lam` |
| {class}`~fempy.constraints.Global` | unknowns of the system with equations of their own, bordered | `z`, `resultant` |

In what follows, the prescribed values are described first, followed by
the ties and their resolution, and by the Lagrange multipliers. Then the
macroscopic gradient is introduced, and the boundary conditions of the
cells of homogenization are built from it. Finally, the global unknowns
and the derivatives of a solution under constraints are discussed. The
linear systems which result from the constraints are solved as described
in [Linear solvers](linear-solvers.md), and the notation follows
[Notation and conventions](../notation.md).

## Prescribed values

A {class}`~fempy.constraints.Dirichlet` constraint prescribes the values
of the chosen components $\mathcal{C}$ of the unknown at the nodes
$\mathcal{N}$:

$$
u_{ai} = \gamma(t) \, \bar{u}_i(\mathbf{x}_a), \qquad a \in \mathcal{N}, \quad i \in \mathcal{C},
$$ (ct-dirichlet)

where $\bar{\mathbf{u}}$ is a constant, an array of values at the nodes
or a function of their coordinates, and $\gamma(t)$ is its amplitude in
time ({func}`~fempy.model.amplitude`). The nodes are given by a node
group, e.g. a side of a mesh, by their numbers or by a domain, e.g. a
boundary. The prescribed degrees of freedom of all the constraints are
merged, and a degree of freedom prescribed twice with different values
is an error. In Newton's method, these are the prescribed degrees of
freedom $p$, Eq. {eq}`ns-newton`. Their change from the start of a step
is brought in by the linear step of Eq. {eq}`ns-lift`. Hence the system
is never evaluated at a state with a jump next to the prescribed nodes,
which would yield the elements there far beyond the solution, e.g. in
plastic flow.

After the solve, the constraint holds the reactions at its nodes:

$$
\mathbf{f}_p = \mathbf{r}_p(\mathbf{u}) + (\mathbf{B}^T \boldsymbol{\lambda})_p,
$$ (ct-reaction)

i.e. the forces which the supports apply to the body, where $\mathbf{r}$
is the residual of the system, Eq. {eq}`ns-newton`. They include the
forces $\mathbf{B}^T \boldsymbol{\lambda}$ of the Lagrange multipliers,
introduced below. The values $\bar{\mathbf{u}}$ may be traced by JAX,
e.g. as a parameter of a function differentiated by {func}`jax.grad`, or
as a function of the coordinates of a mesh which moves. The derivatives
of the solution then include them.

## Ties

A {class}`~fempy.constraints.Tie` links each node $s$ of one group, the
*slave*, to a node $m$ of another group, the *master*, by the linear
relation:

$$
\mathbf{u}_s = \mathbf{R} \, \mathbf{u}_m + \mathbf{b},
$$ (ct-tie)

where $\mathbf{R}$ is an invertible matrix, with one row and one column
per component of the unknown, and $\mathbf{b}$ is an offset, constant or
a function of the positions of the two nodes. The nodes are paired by
their positions: the master points are mapped onto the slave points,
$\mathbf{x}_s = \tau(\mathbf{x}_m)$, within a tolerance relative to the
size of the mesh. By default, $\tau$ is the translation between the
centroids of the two groups. Ties are applied by the following
constraints:

| Constraint | Map $\tau$ | $\mathbf{R}$ | $\mathbf{b}$ |
|---|---|---|---|
| `Periodic(master, slave, jump=b)` | translation | $\mathbf{I}$ | the jump, by default zero |
| `Tie(master, slave, R=-1.0)` | translation | $-\mathbf{I}$ | zero (antiperiodicity) |
| `Tie(master, slave, transform=Rotation(...))` | rotation | $\mathbf{Q}$, or 1 for a scalar | zero (cyclic symmetry) |
| `Affine(nodes, macro=H)` | -- | -- (the ground) | $\mathbf{H} (\mathbf{x}_s - \mathbf{x}_c)$ |

A {class}`~fempy.constraints.Rotation` by the angle $\theta$ about the
axis $\mathbf{e}$ through the point $\mathbf{x}_0$ maps the points and
rotates the components of a vector unknown:

$$
\tau(\mathbf{x}) = \mathbf{Q} \, (\mathbf{x} - \mathbf{x}_0) + \mathbf{x}_0,
\qquad
\mathbf{Q} = \cos\theta \, \mathbf{I} + \sin\theta \, \mathbf{W} + (1 - \cos\theta) \, \mathbf{e} \otimes \mathbf{e},
$$ (ct-rotation)

where $\mathbf{W} \mathbf{v} = \mathbf{e} \times \mathbf{v}$. In two
dimensions, $\mathbf{e}$ is normal to the plane. Thus a sector of a
ring, whose sides are tied by the rotation by its angle, models the
whole ring under a load of cyclic symmetry. An
{class}`~fempy.constraints.Affine` constraint, on the other hand, ties
its nodes to the *ground*, a node of no degrees of freedom, so that they
follow the linear field $\mathbf{H} (\mathbf{x} - \mathbf{x}_c)$ of a
macroscopic gradient $\mathbf{H}$, as described in
[](#conditions-of-a-cell). Here $\mathbf{x}_c$ is the point at which the
field vanishes. A tie with a macroscopic gradient adds $\mathbf{H}
(\mathbf{x}_s - \mathbf{x}_m)$ to its offset.

### Resolution of the ties

The ties of a system are resolved together, when the solve starts. A
node may be tied more than once, e.g. a corner of a periodic cell, which
is tied to the other three corners. The nodes linked to each other by
ties form a *class*, i.e. a connected component of the graph whose edges
are the ties. In each class, one node is chosen as the *representative*
$\rho$: the ground if the class contains it, otherwise the node with the
most prescribed components, and otherwise the node with the lowest
number. The ties are then followed from the representative, breadth
first, which gives each node of the class as an affine function of the
representative:

$$
\mathbf{u}_a = \mathbf{A}_a \, \mathbf{u}_\rho + \mathbf{c}_a,
\qquad
\mathbf{A}_s = \mathbf{R} \, \mathbf{A}_m, \quad
\mathbf{c}_s = \mathbf{R} \, \mathbf{c}_m + \mathbf{b},
$$ (ct-class)

with $\mathbf{A}_\rho = \mathbf{I}$, or $\mathbf{0}$ for the ground, and
$\mathbf{c}_\rho = \mathbf{0}$. A tie followed from its slave to its
master gives $\mathbf{A}_m = \mathbf{R}^{-1} \mathbf{A}_s$ and
$\mathbf{c}_m = \mathbf{R}^{-1} (\mathbf{c}_s - \mathbf{b})$ in the same
way. The ties which are not followed, since both of their nodes have
already been reached, close loops. Each of them gives the equation:

$$
(\mathbf{A}_s - \mathbf{R} \, \mathbf{A}_m) \, \mathbf{u}_\rho = \mathbf{R} \, \mathbf{c}_m + \mathbf{b} - \mathbf{c}_s.
$$ (ct-loop)

If the matrix on the left vanishes, e.g. for a loop of translations
around the corners of a periodic cell, the equation only checks the
consistency of the offsets, and ties which contradict each other are an
error. Otherwise, the loop determines the components on which it acts.
Thus an antiperiodic corner is zero, and so are the components of a
vector normal to the axis of a rotation, at a node on the axis.
Likewise, a prescribed component of a tied node gives an equation for
its representative. All these equations are solved for the components of
the representatives which they determine, and these components are
prescribed. As a result, the unknown is given by its independent degrees
of freedom:

$$
\mathbf{u} = \mathbf{T} \, \tilde{\mathbf{u}} + \mathbf{c},
$$ (ct-reduced)

where $\tilde{\mathbf{u}}$ are the values of the representatives and of
the untied nodes, and $\mathbf{T}$ is a sparse matrix of the blocks
$\mathbf{A}_a$. The start of a solve is projected onto the ties, and the
system is reduced to $\tilde{\mathbf{u}}$ as in Eq. {eq}`ls-tied`. The
reduced matrix $\mathbf{T}^T \mathbf{K} \, \mathbf{T}$, where
$\mathbf{K}$ is the tangent of the system, is symmetric if $\mathbf{K}$
is, so that every solver takes it. The elimination of linear constraints
in this way is a standard technique of the finite element
method{footcite:p}`ainsworth2001`.

After the solve, each tie holds its forces $\boldsymbol{\lambda}$, one
per pair of nodes. The tie applies the forces

$$
\mathbf{f}_s = -\boldsymbol{\lambda}, \qquad \mathbf{f}_m = \mathbf{R}^T \boldsymbol{\lambda}
$$ (ct-tie-forces)

to the slave and to the master, respectively, so that they do no work on
any variation of the unknown which satisfies Eq. {eq}`ct-tie`. The
forces are found from the residual at the solution, from the leaves of
the tree of each class towards its representative. Where the ties close
a loop, only the sum of the forces at each node is unique, and their
split among the ties follows from the order in which the ties are
resolved.

## Lagrange multipliers

A {class}`~fempy.constraints.Lagrange` constraint enforces equations
$\mathbf{g}(\mathbf{u}) = \mathbf{0}$, where $\mathbf{g}$ is any
function of the unknown written with JAX, e.g. the mean value of a
temperature. A stationary point of the energy under these equations
satisfies:

$$
\mathbf{r}(\mathbf{u}) + \mathbf{B}^T \boldsymbol{\lambda} = \mathbf{0},
\qquad
\mathbf{g}(\mathbf{u}) = \mathbf{0},
\qquad
\mathbf{B} = \frac{\partial \mathbf{g}}{\partial \mathbf{u}},
$$ (ct-lagrange)

where $\boldsymbol{\lambda}$ are the Lagrange multipliers. The matrix
$\mathbf{B}$ is obtained by automatic differentiation in the reverse
mode, one row for each equation. Newton's method solves the linearized
equations at the iterate $\mathbf{u}^k$ of Eq. {eq}`ns-newton` for the
increment of the unknown and for the new multipliers:

$$
\begin{bmatrix} \mathbf{K} + \mathbf{K}_\lambda & \mathbf{B}^T \\ \mathbf{B} & \mathbf{0} \end{bmatrix}
\begin{bmatrix} \Delta\mathbf{u} \\ \boldsymbol{\lambda}^{k+1} \end{bmatrix}
=
-\begin{bmatrix} \mathbf{r} \\ \mathbf{g} \end{bmatrix},
\qquad
\mathbf{K}_\lambda = \sum_i \lambda_i^k \, \frac{\partial^2 g_i}{\partial \mathbf{u}^2}.
$$ (ct-lagrange-newton)

The iterations converge when, in addition to the test of [Newton's
method](nonlinear-solution.md#test-of-convergence), $\lVert \mathbf{g}
\rVert \le \text{tol} \, \max(1, \lVert \mathbf{g}^0 \rVert)$, where tol
is the tolerance of that test and $\mathbf{g}^0$ is the value of
$\mathbf{g}$ at the start. An equation whose gradient vanishes at the
current state, e.g. $\int u^2 \, dV = 1$ at $\mathbf{u} = \mathbf{0}$,
cannot be linearized, and it is reported as an error. The second
derivatives of $\mathbf{g}$ enter the matrix only if the constraint is
given its `hessian`. For a linear $\mathbf{g}$ they vanish. For a
nonlinear one, they are provided by {meth}`Lagrange.integral
<fempy.constraints.Lagrange.integral>`, whose equations are integrals
over a domain:

$$
\mathbf{g}(\mathbf{u}) = \int_\Omega \boldsymbol{\varphi}(\mathbf{u}, \nabla\mathbf{u}, \mathbf{x}) \, dV - \bar{\mathbf{g}},
$$ (ct-integral)

where $\boldsymbol{\varphi}$ is a density and $\bar{\mathbf{g}}$ is the
given value of the integral. Then $\mathbf{K}_\lambda$ is the tangent of
the density $\boldsymbol{\lambda} \cdot \boldsymbol{\varphi}$, assembled
as that of an energy, Eq. {eq}`wf-tangent`. As an example, let us
consider the first mode of a string of unit length with fixed ends,
discretized by 20 line3 elements. It makes the energy $\int u'^2 / 2 \,
dx$ stationary under $\int u^2 \, dx = 1$, and its multiplier is
$\lambda = -\omega^2 / 2$, where $\omega$ is the angular frequency of
the mode, $\omega^2 = \pi^2$. Starting from $u = x (1 - x)$, the norms
of the residual $\mathbf{r} + \mathbf{B}^T \boldsymbol{\lambda}$ are as
follows:

| $k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with $\mathbf{K}_\lambda$ | $6.8 \cdot 10^{1}$ | $1.7 \cdot 10^{1}$ | $3.5$ | $3.3 \cdot 10^{-1}$ | $3.9 \cdot 10^{-3}$ | $5.2 \cdot 10^{-7}$ | $5.5 \cdot 10^{-14}$ | | | | |
| without $\mathbf{K}_\lambda$ | $6.8 \cdot 10^{1}$ | $1.1$ | $5.5 \cdot 10^{-1}$ | $1.6 \cdot 10^{-1}$ | $8.9 \cdot 10^{-3}$ | $2.4 \cdot 10^{-5}$ | $1.0 \cdot 10^{-7}$ | $1.1 \cdot 10^{-8}$ | $1.3 \cdot 10^{-9}$ | $1.4 \cdot 10^{-10}$ | $1.5 \cdot 10^{-11}$ |

With the second derivatives, the convergence is quadratic, and the
solution is reached in 7 iterations. Without them, it is linear, and it
takes 11 iterations. In this case, the iteration without
$\mathbf{K}_\lambda$ is the inverse iteration $\mathbf{K} \,
\mathbf{u}^{k+1} = -\mathbf{B}^T \boldsymbol{\lambda}^{k+1} \propto
\mathbf{M} \, \mathbf{u}^k$, where $\mathbf{M}$ is the matrix of $\int
u^2 \, dx$. Its residual therefore decreases by the factor $\omega_1^2 /
\omega_3^2 = 1/9$ in each iteration, where $\omega_1$ and $\omega_3$ are
the angular frequencies of the first and the third mode. The second mode
does not enter, since the symmetric start contains no antisymmetric
modes. Both iterations give $\omega^2 = 9.86962$, i.e. $\pi^2$ within
the error of the discretization.

The matrix of Eq. {eq}`ct-lagrange-newton` is a bordered one, Eq.
{eq}`ls-border`. It is symmetric if $\mathbf{K}$ is, but it is
indefinite. The direct solvers factorize it as a whole, and it is
regular in many cases where $\mathbf{K}$ is not. For instance, the
temperature of a body with prescribed heat fluxes only is determined up
to a constant, which is fixed by its prescribed mean value. The
iterative solvers, on the other hand, solve the bordered system by its
Schur complement, Eq. {eq}`ls-schur`, which needs a regular
$\mathbf{K}$. With ties, $\mathbf{B}$ is replaced by $\mathbf{B} \,
\mathbf{T}$. After the solve, the constraint holds its multipliers,
which are minus the generalized reactions of its equations, and the next
solve starts from them.

## Macroscopic gradient

A {class}`~fempy.constraints.Macro` is the macroscopic gradient
$\mathbf{H}$ of the unknown over a cell, e.g. its average strain. It is
given to the constraints which act on it as their `macro`. Its
conjugate, the macroscopic *flux*, is the average over the volume $V$ of
the cell of the derivative of the energy density $\psi$ with respect to
the gradient of the unknown:

$$
\boldsymbol{\Sigma} = \frac{1}{V} \int_\Omega \frac{\partial \psi}{\partial \nabla\mathbf{u}} \, dV.
$$ (ct-flux)

The gradients and the fluxes of the usual problems are the following:

| Unknown | $\mathbf{H}$ | $\boldsymbol{\Sigma}$ | `sym` |
|---|---|---|---|
| displacement, small strain | the strain $\boldsymbol{\varepsilon}$ | the stress $\boldsymbol{\sigma}$ | `True` |
| displacement, finite strain | $\mathbf{F} - \mathbf{I}$, with the deformation gradient $\mathbf{F}$ | the first Piola-Kirchhoff stress | `False` |
| temperature | $\nabla T$ | minus the heat flux | `False` |

The flux has the sign of the energy, so that in conduction and in
diffusion it is minus the physical flux. The independent components of
the gradient are its unknowns $\mathbf{z}$:

$$
\mathbf{H} = \sum_c z_c \, \mathbf{Z}_c,
$$ (ct-components)

where $\mathbf{Z}_c$ are the basis tensors. For a symmetric gradient
(`sym=True`), a pair of components off the diagonal is one component,
with the entries $ij$ and $ji$ of $\mathbf{Z}_c$ equal to 1 and the
multiplicity $\kappa_c = 2$. Otherwise, $\kappa_c = 1$. Each component
is controlled by one side: either its gradient is given, or its flux,
and the other is found by the solve. Thus the macroscopic strain, the
stress or a mix of their components may be prescribed, e.g. a uniaxial
stress.

The components $\mathbf{z}$ enter the system by the constraints. The
ties add the offsets $\mathbf{H} (\mathbf{x}_s - \mathbf{x}_m)$, or
$\mathbf{H} (\mathbf{x}_s - \mathbf{x}_c)$ of an Affine constraint, so
that Eq. {eq}`ct-reduced` becomes:

$$
\mathbf{u} = \mathbf{T} \, \tilde{\mathbf{u}} + \mathbf{c} + \mathbf{L} \, \mathbf{z},
$$ (ct-macro-dofs)

where the columns of $\mathbf{L}$ are the derivatives of the nodal
values with respect to $\mathbf{z}$. The Lagrange constraints with a
`macro` enforce $\mathbf{g}(\mathbf{u}) - \mathbf{H} = \mathbf{0}$ for
the independent components, which adds the term $\mathbf{B}_z \,
\Delta\mathbf{z}$, $\mathbf{B}_z = -\mathbf{I}$, to their linearization.
Finally, a {class}`~fempy.constraints.MacroEnergy` adds an energy
$U(\mathbf{u}, \mathbf{H})$, described below. The equations of the
components whose flux is given are those of their reactions:

$$
f_{z,c} = \mathbf{L}_c^T (\mathbf{r} + \mathbf{B}^T \boldsymbol{\lambda}) + (\mathbf{B}_z^T \boldsymbol{\lambda})_c + \frac{\partial U}{\partial z_c} = \kappa_c \, V \, \bar{\Sigma}_c,
$$ (ct-macro-eq)

where $\mathbf{L}_c$ is the column of the component, and
$\bar{\Sigma}_c$ is the given flux. For the components whose gradient is
given, the reactions give the flux, $\Sigma_c = f_{z,c} / (\kappa_c V)$.
The reactions are indeed the average of Eq. {eq}`ct-flux`. For an energy
density which depends on the unknown only through its gradient, and
without loads inside the cell, the internal forces satisfy the identity:

$$
\int_\Omega \frac{\partial \psi}{\partial \nabla\mathbf{u}} \, dV = \sum_a \mathbf{r}_a \otimes \mathbf{x}_a,
$$ (ct-average)

for any $\mathbf{u}$, since $\mathbf{r}_a = \int (\partial \psi /
\partial \nabla\mathbf{u}) \, \nabla N_a \, dV$ and $\sum_a N_a
\mathbf{x}_a = \mathbf{x}$ for the shape functions $N_a$ of
isoparametric elements, Eq. {eq}`wf-interpolation`. In equilibrium, the
forces at the free nodes vanish, and the sum runs over the tied and
prescribed nodes only. For the periodic ties, for instance,
$\mathbf{L}_c^T \mathbf{r} = \mathbf{Z}_c : \sum_s \mathbf{r}_s \otimes
(\mathbf{x}_s - \mathbf{x}_m)$, and $\mathbf{r}_m = -\mathbf{r}_s$ at
the solution, so that $\mathbf{L}_c^T \mathbf{r} = \mathbf{Z}_c : \sum_a
\mathbf{r}_a \otimes \mathbf{x}_a = \kappa_c V \Sigma_c$. The flux of
the Macro is thus the volume average of the stress. The identity is also
evaluated directly by {func}`~fempy.assembly.average_stress`.

A Newton iteration with the macroscopic unknowns and the multipliers
solves the bordered system:

$$
\begin{bmatrix}
\mathbf{T}^T \mathbf{K} \, \mathbf{T} & \mathbf{T}^T \mathbf{K}_L & \mathbf{T}^T \mathbf{B}^T \\
\mathbf{K}_L^T \mathbf{T} & \mathbf{K}_{LL} & \mathbf{L}^T \mathbf{B}^T + \mathbf{B}_z^T \\
\mathbf{B} \, \mathbf{T} & \mathbf{B} \, \mathbf{L} + \mathbf{B}_z & \mathbf{0}
\end{bmatrix}
\begin{bmatrix} \Delta\tilde{\mathbf{u}} \\ \Delta\mathbf{z} \\ \boldsymbol{\lambda}^{k+1} \end{bmatrix}
=
-\begin{bmatrix} \mathbf{T}^T \mathbf{r} \\ \mathbf{L}^T \mathbf{r} + \partial U / \partial \mathbf{z} - \bar{\mathbf{f}}_z \\ \mathbf{g} \end{bmatrix},
$$ (ct-macro-border)

where $\mathbf{K}_L = \mathbf{K} \, \mathbf{L} + \mathbf{K}_{uz}$,
$\mathbf{K}_{LL} = \mathbf{L}^T \mathbf{K} \, \mathbf{L} + \mathbf{L}^T
\mathbf{K}_{uz} + \mathbf{K}_{uz}^T \mathbf{L} + \mathbf{K}_{zz}$, and
$\mathbf{K}_{uz}$, $\mathbf{K}_{zz}$ are the second derivatives of the
energy $U$. The matrix $\mathbf{K}$ includes the term
$\mathbf{K}_\lambda$ of Eq. {eq}`ct-lagrange-newton`. The rows and the
columns of $\Delta\mathbf{z}$ are those of the components whose flux is
given, and $\bar{\mathbf{f}}_z$ holds their given reactions, $\kappa_c V
\bar{\Sigma}_c$. This is the system of Eq. {eq}`ls-border`, in which
$\mathbf{K}_{uw}$ and $\mathbf{K}_{wu}$ are made of the last two block
columns and rows, respectively. The given values of a Macro are read at
each solve, so that they may be changed between the steps. A solve
starts from the gradient of the last one, and the change of the given
gradient is brought in by the linear step of Eq. {eq}`ns-lift`, as that
of prescribed values.

## Conditions of a cell

In computational homogenization, the macroscopic response of a
heterogeneous material is found from a *cell*, i.e. a representative or
a statistical volume element of its
microstructure{footcite:p}`kouznetsova2001,miehe2002`. The cell is
loaded by the macroscopic gradient, and its unknown is split into the
macroscopic field and a fluctuation $\mathbf{w}$:

$$
\mathbf{u} = \mathbf{H} \, \tilde{\mathbf{x}} + \mathbf{w},
\qquad
\tilde{\mathbf{x}} = \mathbf{x} - \mathbf{x}_c,
$$ (ct-fluct)

where $\mathbf{x}_c$ is a point of the cell. For a closed boundary
$\Gamma$, the average of the gradient over the volume follows from the
values on the boundary, and the cell is loaded by requiring that:

$$
\frac{1}{V} \int_\Gamma (\mathbf{u} \otimes \mathbf{n})^s \, dS = \mathbf{H},
$$ (ct-mean-strain)

where the superscript $s$ denotes the symmetric part, for a symmetric
gradient. The boundary conditions of the cell enforce Eq.
{eq}`ct-mean-strain`, and they satisfy the condition of
Hill{footcite:p}`hill1963`, i.e. the average of the energy product
equals the product of the averages. Several conditions do so, and they
give different apparent tensors of a cell which is not large enough to
be representative{footcite:p}`huet1990,hazanov1994`. fempy provides the
following ones:

| Conditions | Constraint | On the boundary |
|---|---|---|
| kinematic uniform (KUBC) | {class}`~fempy.constraints.Affine` | $\mathbf{w} = \mathbf{0}$ |
| periodic (PBC) | {class}`~fempy.constraints.Periodic` | $\mathbf{w}$ periodic, the traction antiperiodic |
| generalized | {class}`~fempy.constraints.Generalized` | springs hold $\mathbf{w}$, the average of Eq. {eq}`ct-mean-strain` |
| minimal kinematic (MKBC) | {class}`~fempy.constraints.Minimal` | the average of Eq. {eq}`ct-mean-strain`, a uniform traction |

The kinematic uniform conditions give the stiffest tensor, and the
minimal kinematic ones the softest. The generalized conditions lie
between them, and so do the periodic ones. However, the periodic and the
generalized conditions are not ordered with respect to each other in
general, since their order depends on the stiffness of the springs and
on the cell. Under the generalized conditions, the condition of Hill
holds with the energy of the springs included. Under each of the
conditions, the gradient, the flux or a mix of their components is given
by the Macro.

### Kinematic uniform and periodic conditions

The kinematic uniform conditions prescribe the macroscopic field on the
whole boundary, $\mathbf{w} = \mathbf{0}$, i.e. $\mathbf{u} = \mathbf{H}
\, \tilde{\mathbf{x}}$ on $\Gamma$. They are the ties of an Affine
constraint to the ground. The periodic conditions, on the other hand,
tie each pair of opposite sides of the cell, one Periodic constraint per
pair:

$$
\mathbf{u}_s - \mathbf{u}_m = \mathbf{H} \, (\mathbf{x}_s - \mathbf{x}_m),
$$ (ct-periodic)

so that the fluctuation is periodic, while the tractions are
antiperiodic by equilibrium. The mesh must be periodic, i.e. with the
same nodes on the opposite sides. The corners of the cell close loops of
the ties, which are consistent by Eq. {eq}`ct-loop`. The periodic
conditions leave the translation of the cell free, and it is fixed by
one node, e.g. `Dirichlet([0])`. A rotation, on the other hand, would
change the jumps of Eq. {eq}`ct-periodic`, and therefore it is excluded.

### Minimal kinematic conditions

The minimal kinematic conditions{footcite:p}`mesarovic2005` prescribe
only the average of Eq. {eq}`ct-mean-strain`, by a Lagrange constraint
with the multipliers $\boldsymbol{\Lambda}$, a tensor of the shape of
$\mathbf{H}$. Otherwise the boundary is free. The stationarity with
respect to the values on the boundary then gives a uniform traction
$\mathbf{t}$, and the reactions of Eq. {eq}`ct-macro-eq` give the flux:

$$
\mathbf{t} = -\frac{1}{V} \, \boldsymbol{\Lambda} \, \mathbf{n},
\qquad
\boldsymbol{\Sigma} = -\frac{1}{V} \, \boldsymbol{\Lambda}.
$$ (ct-minimal)

Under a given stress, these are therefore the static uniform conditions,
$\mathbf{t} = \boldsymbol{\Sigma} \, \mathbf{n}$. The average leaves the
rigid motions of the cell free: the translations, the rotations for a
symmetric gradient, and the constant of a scalar unknown. They are fixed
by further equations, of the mean value of $\mathbf{u}$ and of its mean
rotation over the boundary,

$$
\int_\Gamma \mathbf{u} \, dS = \mathbf{0},
\qquad
\int_\Gamma \operatorname{skw}(\mathbf{u} \otimes \mathbf{n}) \, dS = \mathbf{0},
$$ (ct-rigid)

for those rigid motions which the average does not determine, where
$\operatorname{skw}$ denotes the skew-symmetric part. Their multipliers
vanish by equilibrium, so that the solution is that of the average
alone, with its rigid motion fixed, and no nodes need to be fixed. The
matrix $\mathbf{K}$ of the cell, however, stays singular, and only the
constraints remove its rigid-body modes. Hence the bordered system is
solved by a direct solver, see [The linear
system](linear-solvers.md#the-linear-system).

### Generalized conditions

The generalized conditions{footcite:p}`wojciechowski2022` prescribe the
average of Eq. {eq}`ct-mean-strain`, as the minimal kinematic ones, and
in addition they hold the boundary of the cell by springs to the
macroscopic field. The springs stand for the material outside of the
cell. The stationary point is found of the functional:

$$
\Pi = \int_\Omega \psi \, dV + \frac{1}{2} \int_\Gamma \mathbf{w} \cdot \mathbf{D} \, \mathbf{w} \, dS + \boldsymbol{\Lambda} : \left( \frac{1}{V} \int_\Gamma (\mathbf{u} \otimes \mathbf{n})^s \, dS - \mathbf{H} \right),
$$ (ct-generalized)

with $\mathbf{w} = \mathbf{u} - \mathbf{H} \, \tilde{\mathbf{x}}$. The
stiffness of the springs per unit area follows from the stiffness tensor
$\mathbb{C}$ of the material outside and from a length $\ell$:

$$
\mathbf{D} = \frac{1}{\ell} \, \mathbf{n} \cdot \mathbb{C} \cdot \mathbf{n},
\qquad
D_{ik} = \frac{1}{\ell} \, C_{ijkl} \, n_j \, n_l,
$$ (ct-springs)

where $\mathbf{n} \cdot \mathbb{C} \cdot \mathbf{n}$ is the acoustic
tensor ({func}`~fempy.tensor.acoustic`). The tensor $\mathbb{C}$ is
given as a constant, as a field, or as the model of the cell, whose
moduli are then taken in the element next to each side of the boundary.
Alternatively, $\mathbf{D}$ is given directly. The conditions tend to
the kinematic uniform ones for $\ell \to 0$, and to the minimal
kinematic ones for $\ell \to \infty$. The mesh does not need to be
periodic, and the springs fix the rigid motion of the cell, also under a
given stress. The flux of the Macro is the average of the stress over
the cell:

$$
\boldsymbol{\Sigma} = -\frac{1}{V} \left( \boldsymbol{\Lambda} + \int_\Gamma \mathbf{D} \, \mathbf{w} \otimes \tilde{\mathbf{x}} \, dS \right)^s.
$$ (ct-generalized-flux)

The volume $V$ is that of the whole cell, together with its holes, so
that the holes count at zero stress. For a closed boundary, it is found
by the divergence theorem:

$$
V = \frac{1}{d} \int_\Gamma \mathbf{x} \cdot \mathbf{n} \, dS,
$$ (ct-volume)

where $d$ is the dimension. Holes which are cut by the boundary of the
cell, however, leave it open, and then $V$ must be given. In this case,
the average is that of the fluctuation, $\int_\Gamma (\mathbf{w} \otimes
\mathbf{n})^s \, dS = \mathbf{0}$, i.e.:

$$
\frac{1}{V} \int_\Gamma (\mathbf{u} \otimes \mathbf{n})^s \, dS = (\mathbf{H} \, \mathbf{G})^s,
\qquad
\mathbf{G} = \frac{1}{V} \int_\Gamma \tilde{\mathbf{x}} \otimes \mathbf{n} \, dS,
$$ (ct-open)

where $\mathbf{G} = \mathbf{I}$ for a closed boundary, and
$\boldsymbol{\Lambda} \mathbf{G}^T$ takes the place of
$\boldsymbol{\Lambda}$ in Eq. {eq}`ct-generalized-flux`. The same holds
for the minimal kinematic conditions. The uniform traction must then
balance on the remaining boundary, so that the stress across a cut side
is zero. The springs of the generalized conditions, on the other hand,
carry such a stress. The quadrature of the sides of the boundary is
raised where it is needed, since with the single point of the sides of
linear elements the springs would not resist a displacement which
alternates from node to node.

The generalized conditions are made of two constraints: a Lagrange
constraint of the average and a {class}`~fempy.constraints.MacroEnergy`
of the springs. The latter adds any energy of the unknown and of the
macroscopic gradient,

$$
U(\mathbf{u}, \mathbf{H}) = \int_{\Omega_U} \psi_U(\mathbf{u}, \nabla\mathbf{u}, \mathbf{x}, \mathbf{H}) \, dV,
$$ (ct-macro-energy)

over a domain $\Omega_U$, e.g. the boundary. Its first derivatives enter
the residual and the reactions of Eq. {eq}`ct-macro-eq`, and its second
derivatives enter the matrix of Eq. {eq}`ct-macro-border`, all by
automatic differentiation. Conditions of other forms can thus be
assembled from the same parts.

### Apparent tensors

The *apparent* tensor of a cell is the derivative of its flux with
respect to its gradient,

$$
\mathbb{C}_{app} = \frac{\partial \boldsymbol{\Sigma}}{\partial \mathbf{H}},
$$ (ct-apparent)

e.g. the stiffness of an elastic cell or the conductivity of a heat
cell. It is computed by {func}`~fempy.homogenization.apparent` with
{func}`jax.jacfwd` through the solution, one direction for each
independent component of the gradient, as described in
[](#derivatives-of-the-solution). A list of cells, e.g. an ensemble of
random material fields on one mesh, gives the stack of their tensors. If
the tensors do not depend on the state, the cells are solved as one
batch, with one call of the linear solver for all of them. Moreover,
{func}`~fempy.homogenization.self_consistent` makes the springs of the
generalized conditions from the apparent tensor of the cells themselves.
It solves the fixed point

$$
\mathbb{C}_s = \operatorname{reduce}\big( \mathbb{C}_{app}(\mathbf{D}(\mathbb{C}_s)) \big)
$$ (ct-self-consistent)

by Newton's method, with the Jacobian obtained by forward derivatives
through the cells. Here $\mathbb{C}_s$ is the self-consistent tensor,
$\mathbf{D}(\mathbb{C}_s)$ are the springs of Eq. {eq}`ct-springs` with
$\mathbb{C} = \mathbb{C}_s$, and $\operatorname{reduce}$ is by default
the mean over the cells. The iteration starts from the Voigt mean of the
moduli of the cells.

The apparent tensors under the different conditions are compared below
for a periodic array of square inclusions of the side $h/2$, at the
centres of the squares of the period $h$, i.e. of the volume fraction
0.25. The inclusions have the Young's modulus $E_i = 10 E_m$, where
$E_m$ is that of the matrix, and $\nu = 0.3$ in both phases, in plane
strain. The square cells of the side $L = h$, $2h$ and $4h$ are meshed
by quad8 elements, 32 per period. The periodic conditions give the same
tensor for every size of the cell, since the medium is periodic:
$C_{1111} = 1.955 \, E_m$ and $C_{1212} = 0.5215 \, E_m$. These are the
effective moduli of the medium. The deviations of the other conditions
from them are as follows, in per cent:

| $L/h$ | | minimal | generalized, $\ell = h$ | generalized, $\ell = 0.33 h$ | self-consistent, $\ell = h$ | self-consistent, $\ell = 0.33 h$ | affine |
|---|---|---|---|---|---|---|---|
| 1 | $C_{1111}$ | $-3.91$ | $-2.52$ | $-1.41$ | $-2.19$ | $-1.06$ | $+0.51$ |
| 2 | $C_{1111}$ | $-1.98$ | $-1.27$ | $-0.74$ | $-1.12$ | $-0.57$ | $+0.25$ |
| 4 | $C_{1111}$ | $-0.94$ | $-0.63$ | $-0.38$ | $-0.56$ | $-0.29$ | $+0.13$ |
| 1 | $C_{1212}$ | $-1.93$ | $+0.18$ | $+2.62$ | $+0.83$ | $+3.57$ | $+8.70$ |
| 2 | $C_{1212}$ | $-1.10$ | $-0.10$ | $+1.00$ | $+0.20$ | $+1.43$ | $+3.76$ |
| 4 | $C_{1212}$ | $-0.59$ | $-0.09$ | $+0.45$ | $+0.06$ | $+0.65$ | $+1.72$ |

The generalized conditions lie between the minimal kinematic and the
kinematic uniform ones, and they are stiffer for a shorter $\ell$. The
self-consistent springs are stiffer than those of the matrix, since the
inclusions stiffen the cell, and so they bring the conditions closer to
the kinematic uniform ones. All the deviations roughly halve with each
doubling of the cell, i.e. they decrease as $h / L$, in proportion to
the share of the layer next to the boundary which the conditions
disturb. The apparent tensors thus converge to the effective one as the
cell grows{footcite:p}`huet1990,ostojastarzewski2006`. No single length
removes the deviations of all the components: the generalized conditions
with $\ell = h$ give the shear modulus within 0.2 % at every size, but
not $C_{1111}$. The choice of $\ell$ is therefore a part of the model of
a cell. For the conductivities of soils, $\ell$ equal to 0.33 times the
size of the grains gave means of ensembles nearly independent of the
size of the cell{footcite:p}`wojciechowski2023`. The self-consistent
iteration took 3 Newton iterations in each case.

The solutions of one cell under different conditions differ by rigid
motions as well. Therefore {func}`~fempy.constraints.recenter` moves a
solution rigidly, such that its fluctuation has a zero mean and a zero
mean rotation over the cell, after which the solutions can be compared.

## Global unknowns

A {class}`~fempy.constraints.Global` constraint adds unknowns
$\mathbf{y}$ of the system itself, which, unlike those of a Macro, enter
the residual directly. They come with equations of their own:

$$
\mathbf{r}(\mathbf{u}, \mathbf{y}) = \mathbf{0},
\qquad
\mathbf{q}(\mathbf{u}, \mathbf{y}) = \mathbf{0},
$$ (ct-global)

which are solved together by Newton's method. The blocks $\partial
\mathbf{r} / \partial \mathbf{y}$, $\partial \mathbf{q} / \partial
\mathbf{u}$ and $\partial \mathbf{q} / \partial \mathbf{y}$ are obtained
by automatic differentiation, and they border the matrix of Eq.
{eq}`ct-macro-border` with further rows and columns. The unknowns are
read from the arguments of the system, and those which are given keep
their values. Generalized plane strain
({class}`~fempy.model.OutOfPlane`) is built in this way. Its unknowns
are the out-of-plane strain and the two curvatures, while its equations
are those of the axial force and of the two bending moments of the
section, see [Two-dimensional
problems](../laws/elasticity.md#two-dimensional-problems).

## Derivatives of the solution

The solution under constraints is differentiable, in the forward and the
reverse mode, with respect to the parameters of the system, the
prescribed values, the given components of a Macro, the parameters of a
MacroEnergy and the given unknowns of a Global, whenever these are
traced by JAX. The derivatives follow from the implicit function theorem
at the solution. The tangent of the bordered system of Eq.
{eq}`ct-macro-border` is solved by its Schur complement, Eq.
{eq}`ls-schur`, with the factorization kept from the last iteration, see
[Derivatives of the
solution](linear-solvers.md#derivatives-of-the-solution). This holds
also under the minimal kinematic conditions, for which the tangent of
the cell alone is singular (see [The linear
system](linear-solvers.md#the-linear-system)). A given component of the
gradient moves its unknown $z_c$, while a given component of the flux
changes the load $\bar{f}_{z,c}$. In this way, the apparent tensor of
Eq. {eq}`ct-apparent` takes a single linear solve with all its
directions as the columns. It is differentiable in turn, e.g. with
respect to the material parameters of the cell and to $\ell$.

The results which the constraints hold, i.e. the reactions, the
multipliers and the gradient and the flux of a Macro, have their
derivatives inside the function which is differentiated. After it, they
are plain arrays again, from which the next solve starts. With a
nonlinear Lagrange constraint, the term $\mathbf{K}_\lambda$ enters the
derivatives only if its `hessian` is given. Finally, the derivatives
with respect to the coordinates of the nodes leave out the geometry
which the constraints compute when they are made. This is the pairing
and the offsets $\mathbf{H} (\mathbf{x}_s - \mathbf{x}_m)$ of the ties
and the default volume of a cell. It is also the operator of the average
of the minimal and the generalized conditions, the operator of the rigid
motions of the minimal ones and the normals of the springs of the
generalized ones. This is exact as long as the boundary of the cell does
not move, e.g. for an interface which moves inside it.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\mathbf{u}$, $u_{ai}$ | unknown of any field, i.e. the vector of its nodal values, and its component $i$ at the node $a$ | `u` of {func}`~fempy.solvers.newton` |
| $\mathbf{g}$ | equations of a Lagrange constraint, $\mathbf{g}(\mathbf{u}) = \mathbf{0}$ | `g` of {class}`~fempy.constraints.Lagrange` |
| $\mathcal{C}$, $\mathcal{N}$ | prescribed components and nodes | `comps`, `nodes` of {class}`~fempy.constraints.Dirichlet` |
| $\gamma(t)$ | amplitude in time | `amplitude` of {class}`~fempy.constraints.Dirichlet`, {func}`~fempy.model.amplitude` |
| $\bar{\mathbf{u}}$, $\bar{u}_i$ | prescribed values | `value` of {class}`~fempy.constraints.Dirichlet` |
| $p$ | prescribed degrees of freedom, as a subscript | |
| $\mathbf{f}_p$ | reactions, Eq. {eq}`ct-reaction` | `reaction` of {class}`~fempy.constraints.Dirichlet` |
| $\mathbf{r}$, $\mathbf{r}_a$ | residual of the system, its value at the node $a$ | {func}`~fempy.assembly.residual` |
| $\mathbf{B}$ | matrix of the constraints, $\partial \mathbf{g} / \partial \mathbf{u}$ | |
| $\boldsymbol{\lambda}$, $\lambda_i$ | Lagrange multipliers, also the forces of the ties | `lam` of {class}`~fempy.constraints.Lagrange` and {class}`~fempy.constraints.Tie` |
| $s$, $m$ | slave and master node of a tie, as subscripts | `slave`, `master` of {class}`~fempy.constraints.Tie` |
| $\mathbf{R}$ | matrix of a tie, Eq. {eq}`ct-tie` | `R` of {class}`~fempy.constraints.Tie` |
| $\mathbf{b}$ | offset of a tie | `b` of {class}`~fempy.constraints.Tie`, `jump` of {class}`~fempy.constraints.Periodic` |
| $\tau$ | map of the master points onto the slave points | `transform` of {class}`~fempy.constraints.Tie`, `shift` of {class}`~fempy.constraints.Periodic` |
| $\mathbf{Q}$ | rotation, Eq. {eq}`ct-rotation` | {meth}`Rotation.matrix <fempy.constraints.Rotation.matrix>` |
| $\mathbf{H}$ | macroscopic gradient | `grad` (`strain`) of {class}`~fempy.constraints.Macro`, `macro` of the constraints |
| $\mathbf{x}_c$ | point at which the macroscopic field vanishes | `center` of {class}`~fempy.constraints.Affine`, {class}`~fempy.constraints.Generalized` and {class}`~fempy.constraints.Minimal` |
| $\theta$ | angle of a rotation | `angle` of {class}`~fempy.constraints.Rotation` |
| $\mathbf{e}$ | unit vector of the axis of a rotation | `axis` of {class}`~fempy.constraints.Rotation` |
| $\mathbf{x}_0$ | point of the axis of a rotation | `center` of {class}`~fempy.constraints.Rotation` |
| $\mathbf{W}$ | skew matrix of the cross product with $\mathbf{e}$ | |
| $\rho$ | representative of a class of tied nodes, as a subscript | |
| $\mathbf{A}_a$, $\mathbf{c}_a$ | matrix and offset of the node $a$ in terms of its representative, Eq. {eq}`ct-class` | |
| $\mathbf{T}$, $\mathbf{c}$ | matrix and offset of the elimination of the ties, Eq. {eq}`ct-reduced` | |
| $\tilde{\mathbf{u}}$ | independent degrees of freedom | |
| $\mathbf{K}$ | tangent of the system | {func}`~fempy.assembly.tangent` |
| $\mathbf{f}_s$, $\mathbf{f}_m$ | forces of a tie on the slave and on the master | |
| $\mathbf{u}^k$, $k$ | iterate of Newton's method and its number | |
| $\mathbf{K}_\lambda$ | second derivatives of the constraints, Eq. {eq}`ct-lagrange-newton` | `hessian` of {class}`~fempy.constraints.Lagrange` |
| $\Delta\mathbf{u}$, $\Delta\tilde{\mathbf{u}}$, $\Delta\mathbf{z}$ | increments in an iteration of Newton's method | |
| $\text{tol}$ | tolerance of the test of convergence | `tol` of {func}`~fempy.solvers.newton` |
| $\mathbf{g}^0$ | value of $\mathbf{g}$ at the start | |
| $\boldsymbol{\varphi}$ | density of an integral constraint | `phi` of {meth}`Lagrange.integral <fempy.constraints.Lagrange.integral>` |
| $\bar{\mathbf{g}}$ | given value of an integral constraint | `value` of {meth}`Lagrange.integral <fempy.constraints.Lagrange.integral>` |
| $\omega$, $\omega_1$, $\omega_3$ | angular frequencies of a string, of its first and of its third mode | |
| $\mathbf{M}$ | matrix of $\int u^2 \, dx$ | |
| $V$ | volume of a cell | `volume` of {class}`~fempy.constraints.Macro` |
| $\boldsymbol{\Sigma}$, $\Sigma_c$ | macroscopic flux, Eq. {eq}`ct-flux`, and its component $c$ | `flux` (`stress`) of {class}`~fempy.constraints.Macro` |
| $\psi$ | energy density of the system | `psi` of {func}`~fempy.assembly.energy` |
| $\mathbf{F}$ | deformation gradient | |
| $T$ | temperature | field `T` of {class}`~fempy.model.Heat` |
| $\mathbf{z}$, $z_c$ | independent components of the macroscopic gradient | |
| $\mathbf{Z}_c$ | basis tensor of the component $c$, Eq. {eq}`ct-components` | |
| $\kappa_c$ | multiplicity of the component $c$ | |
| $\mathbf{L}$, $\mathbf{L}_c$ | derivatives of the nodal values with respect to $\mathbf{z}$, Eq. {eq}`ct-macro-dofs`, and the column of the component $c$ | |
| $\mathbf{B}_z$ | derivatives of the equations of a Lagrange constraint with respect to $\mathbf{z}$ | |
| $U$ | energy of the unknown and of the macroscopic gradient, Eq. {eq}`ct-macro-energy` | {class}`~fempy.constraints.MacroEnergy` |
| $f_{z,c}$, $\bar{\mathbf{f}}_z$ | reaction of the component $c$, Eq. {eq}`ct-macro-eq`, and the given reactions | |
| $\bar{\Sigma}_c$ | given flux of the component $c$ | `flux` (`stress`) of {class}`~fempy.constraints.Macro` |
| $N_a$ | shape function of the node $a$ | |
| $\mathbf{K}_L$, $\mathbf{K}_{LL}$ | blocks of the bordered matrix, Eq. {eq}`ct-macro-border` | |
| $\mathbf{K}_{uz}$, $\mathbf{K}_{zz}$ | second derivatives of $U$ | |
| $\mathbf{K}_{uw}$, $\mathbf{K}_{wu}$ | border blocks of Eq. {eq}`ls-border` | |
| $\mathbf{w}$ | fluctuation, Eq. {eq}`ct-fluct` | |
| $\tilde{\mathbf{x}}$ | position relative to $\mathbf{x}_c$ | |
| $\Gamma$ | boundary of a cell | `where` of {class}`~fempy.constraints.Generalized` and {class}`~fempy.constraints.Minimal` |
| $(\cdot)^s$ | symmetric part | {func}`T.sym <fempy.tensor.sym>` |
| $\boldsymbol{\Lambda}$ | multipliers of the average gradient | `lam` of {class}`~fempy.constraints.Minimal` and {class}`~fempy.constraints.Generalized` |
| $\mathbf{t}$ | traction | |
| $\Pi$ | functional of the generalized conditions, Eq. {eq}`ct-generalized` | |
| $\mathbf{D}$ | stiffness of the springs per unit area, Eq. {eq}`ct-springs` | `D` of {class}`~fempy.constraints.Generalized` |
| $\ell$ | length of the springs | `ell` of {class}`~fempy.constraints.Generalized` |
| $d$ | dimension | {attr}`Domain.ndime <fempy.domain.Domain.ndime>` |
| $\mathbf{G}$ | tensor of an open boundary, Eq. {eq}`ct-open` | `G` of {class}`~fempy.constraints.Generalized` and {class}`~fempy.constraints.Minimal` |
| $\Omega_U$, $\psi_U$ | domain and density of $U$ | `d`, `psi` of {class}`~fempy.constraints.MacroEnergy` |
| $\mathbb{C}_{app}$ | apparent tensor, Eq. {eq}`ct-apparent` | {func}`~fempy.homogenization.apparent` |
| $\mathbb{C}_s$ | self-consistent tensor | {func}`~fempy.homogenization.self_consistent` |
| $\operatorname{reduce}$ | reduction of the apparent tensors of the cells | `reduce` of {func}`~fempy.homogenization.self_consistent` |
| $h$ | period of an array of inclusions | |
| $L$ | side of a square cell | |
| $\mathbf{y}$ | global unknowns | `z` of {class}`~fempy.constraints.Global` |
| $\mathbf{q}$ | equations of the global unknowns | `rows` of {class}`~fempy.constraints.Global` |

## Verification

The constraints are verified by the tests in
`fempy/tests/test_constraints.py`, `fempy/tests/test_macro_energy.py`,
`fempy/tests/test_generalized.py`,
`fempy/tests/test_generalized_holes.py`,
`fempy/tests/test_generalized_model.py`,
`fempy/tests/test_generalized_plane.py` and
`fempy/tests/test_homogenization.py`. In these tests, the following
properties are checked:

- The periodic and the antiperiodic solutions of the Poisson equation
  converge to the exact ones, by a factor above 8 when the elements are
  halved, and a sector of a ring tied by a rotation gives the solution
  of Lamé within $10^{-5}$ of the prescribed displacement, while the
  same sector without the tie does not.
- Antiperiodic corners and a vector on the axis of a rotation are zero,
  chains of ties are projected, a prescribed slave moves to its master,
  and contradicting ties and prescribed values are errors. The tie
  forces balance the residual at every tied node.
- A prescribed mean value makes a problem with prescribed fluxes only
  regular, and the bordered system and its Schur complement agree. A
  nonlinear constraint converges in fewer iterations with its Hessian
  than without it, to the same solution, and the pressure of a
  neo-Hookean block stretched at a constant volume is its multiplier.
- The identity of Eq. {eq}`ct-average` holds for any displacement. Under
  every condition, a homogeneous cell gives $\mathbf{u} = \mathbf{H} \,
  \mathbf{x}$ and the stiffness of its material (the patch test), and a
  laminate gives the exact effective stress. The flux of a Macro is the
  volume average of the stress, also with holes cut by the boundary.
- The strain, the stress and mixed controls give the same solution, e.g.
  a uniaxial stress the Poisson effect of plane strain. The minimal
  kinematic conditions under a given stress equal the uniform traction
  $\boldsymbol{\Sigma} \, \mathbf{n}$. A step of the macroscopic strain,
  brought in by the linear step, equals a solve from scratch.
- The minimal kinematic, the periodic and the kinematic uniform
  conditions are ordered as quadratic forms, and the generalized
  conditions lie between the first and the last, decreasing with $\ell$
  and reaching both limits. The condition of Hill holds for them, with
  the energy of the springs.
- The generalized conditions of a cell with a hole cut by its boundary,
  and of a heat cell with an anisotropic inclusion, agree with an
  earlier implementation of these conditions within $10^{-12}$.
- The apparent tensors equal the stresses of the unit strains, and they
  have the minor and the major symmetries. Their derivatives with
  respect to the material parameters and to $\ell$ agree in the forward
  and the reverse mode with finite differences, and so do those of a
  laminate whose interface moves. Every solver, cuDSS included, gives
  the same tensors and derivatives.
- Generalized plane strain gives the axial force, the pure and the
  biaxial bending of beam theory, the thermal strains, the
  moment-curvature relation of a plastic section, and the mid-section of
  a three-dimensional prism.

The size convergence of the apparent conductivity of random cells under
these conditions is studied in [Size of random
cells](../verification.md#size-of-random-cells) of the verification
studies.

## References

```{footbibliography}
```
