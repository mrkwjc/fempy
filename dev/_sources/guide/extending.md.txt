# Extending fempy

The built-in laws and physics of fempy cover the common cases. Other
ones are added by the user, without changes to fempy itself. A new law
is a class with a single method, which gives the stress of the strain or
the flux of the gradient. A new yield surface gives only its equivalent
stress, and a new problem of a continuous field only its energy density
or its weak form. Everything else is derived by fempy. In particular,
the consistent tangents and the derivatives with respect to the
parameters are obtained by automatic differentiation. The new parts are
also compiled, batched and run on a GPU in the same way as the built-in
ones. In what follows, a solid law is written first, without and then
with internal variables, and its linearity is declared and checked. Then
a diffusion law, a yield surface and a weak form of the user's own are
added. Finally, the rules for such objects are summarized. Each example
is checked against a closed-form solution, which is the first test of
any new part.

## A solid law

A solid law is a subclass of {class}`~fempy.materials.Solid`. Its method
`stress(eps, state)` takes the strain, a 3 × 3 tensor, and the state of
the point before the step. It returns the stress and the new state. Let
us consider a nonlinear elastic law, whose shear modulus decreases with
the shear strain:

$$
\boldsymbol{\sigma} = K \operatorname{tr}(\boldsymbol{\varepsilon}) \, \mathbf{I} + 2 G \, \mathbf{e}, \qquad G = \frac{G_0}{1 + 2 \, \mathbf{e} : \mathbf{e} / \gamma_r^2},
$$

with the bulk modulus $K$, the deviator $\mathbf{e}$ of the strain, the
initial shear modulus $G_0$ and the reference shear strain $\gamma_r$.
The law is written as follows:

```python
import jax.numpy as jnp
from fempy import materials as M


class Softening(M.Solid):
    """Elasticity with a shear modulus that decreases with the strain."""

    def __init__(self, K, G0, gr):
        self.K, self.G0, self.gr = K, G0, gr

    def stress(self, eps, state):
        e = eps - jnp.trace(eps) / 3 * jnp.eye(3)
        G = self.G0 / (1 + 2 * jnp.sum(e * e) / self.gr**2)
        return self.K * jnp.trace(eps) * jnp.eye(3) + 2 * G * e, state
```

The parameters of the law are its attributes. The law has no state, so
it returns the state as it was given. Its tangent, the derivative of the
stress with respect to the strain, is not written. It is derived by
automatic differentiation wherever it is needed, i.e. in the Newton
iterations and in the derivatives of the results. The law is
three-dimensional, and plane strain, plane stress and axisymmetry are
taken care of by the model.

Let us shear a square uniformly, by prescribing the displacement $u_x =
\gamma y$ on its whole boundary. The strain is then uniform, with
$\mathbf{e} : \mathbf{e} = \gamma^2 / 2$, so that the shear stress is

$$
\tau = G \gamma = \frac{G_0 \gamma}{1 + (\gamma / \gamma_r)^2}.
$$

It is the largest at $\gamma = \gamma_r$, and it decreases beyond. The
shear strain is increased to $2 \gamma_r$ in four steps, and the mean
shear stress over the Gauss points is recorded:

```python
from fempy import Analysis, Dirichlet, shapes


def simple_shear(x):
    return jnp.stack([x[:, 1], 0 * x[:, 0]], axis=1)


gamma = 2e-3
d = shapes.rectangle(1.0, 1.0, nx=2, ny=2, etype="quad8")
law = Softening(K=100.0, G0=50.0, gr=1e-3)
shear = Dirichlet(d.boundary, simple_shear, amplitude=([0, 1], [0, gamma]))
an = Analysis(d, law, constraints=[shear])
times = [0.25, 0.5, 0.75, 1.0]
res = an.run(times, record={"tau": lambda an: an.stress.mean()[0, 1]})
for t, tau in zip(times, res["tau"]):
    g = gamma * t
    exact = law.G0 * g / (1 + (g / law.gr) ** 2)
    print(f"gamma {g:.1e}: tau {tau:.6f}, closed form {exact:.6f}")
```

```text
gamma 5.0e-04: tau 0.020000, closed form 0.020000
gamma 1.0e-03: tau 0.025000, closed form 0.025000
gamma 1.5e-03: tau 0.023077, closed form 0.023077
gamma 2.0e-03: tau 0.020000, closed form 0.020000
```

The function `simple_shear` gives the shape of the prescribed
displacements, and the amplitude, a table of times and values, scales it
by $\gamma t$. The computed stresses agree with the closed form. The
mean of a field over its points is given by {meth}`Field.mean
<fempy.fields.Field.mean>`, here a 3 × 3 tensor, whose entry `[0, 1]` is
the shear stress.

## Internal variables

A law with a history keeps its internal variables in its state. The
class attributes `state_shapes` and `state_names` give the shapes of the
entries at a point and their names. The state is zero at the start,
unless the analysis is given other values (`state=`), and the law
returns its new value at each step. The analysis keeps the state of the
last converged step, and gives its entries as results by their names.
Let us consider an isotropic damage with an exponential softening:

$$
\boldsymbol{\sigma} = (1 - d) \, \mathbb{C} : \boldsymbol{\varepsilon}, \qquad d = 1 - \frac{\kappa_0}{\kappa} \exp\left(-\frac{\kappa - \kappa_0}{\kappa_f}\right) \quad \text{for } \kappa > \kappa_0,
$$

and $d = 0$ otherwise. The internal variable $\kappa$ is the largest
equivalent strain $\sqrt{\boldsymbol{\varepsilon} :
\boldsymbol{\varepsilon}}$ reached so far, $\kappa_0$ is the strain at
the onset of damage and $\kappa_f$ controls the softening:

```python
class ExpDamage(M.Solid):
    """Isotropic damage with an exponential softening."""

    state_shapes = ((),)
    state_names = internal = ("kappa",)
    linearity = "affine"

    def __init__(self, C, k0, kf):
        self.C, self.k0, self.kf = C, k0, kf

    def damage(self, kappa):
        k = jnp.maximum(kappa, self.k0)
        return 1 - self.k0 / k * jnp.exp(-(k - self.k0) / self.kf)

    def stress_at(self, eps, state):
        sig = jnp.einsum("ijkl,kl->ij", self.C, eps)
        return (1 - self.damage(state[0])) * sig, state

    def stress(self, eps, state):
        (kappa,) = state                        # of the last converged step
        e = jnp.sqrt(jnp.sum(eps * eps) + 1e-30)
        kappa = jnp.maximum(kappa, e)           # its new value
        return self.stress_at(eps, (kappa,))    # the stress, the new state
```

The state is a tuple with one entry, a number at each point, which the
name `"kappa"` refers to. It is zero at the start. The method `stress`
receives the state of the last converged step, computes the new value of
$\kappa$ from it, and returns it as the new state, the second value of
its result. Within a step, every Newton iteration starts from the state
of the last converged step, never from that of the previous iteration.
Only when the step has converged does the analysis evaluate the law once
more, at the converged strain, and keep the state that it returns. Thus
$\kappa$ is updated once per step, as in the backward Euler method.

Besides `stress`, the law gives `stress_at(eps, state)`, the stress at
the given internal variables, which do not evolve. The attribute
`internal` names the entries that are internal variables. Both are
optional. They are needed by the regularizations in time,
{class}`~fempy.materials.Implex` and {class}`~fempy.materials.Delayed`,
which wrap a law through these two only (see [Regularizations in
time](../theory/laws/regularization.md)). The small number under the
square root keeps the derivative of the equivalent strain finite at zero
strain. Without it, the derivative of the square root at zero, which is
infinite, is multiplied by zero, and the tangent of the first step is
NaN.

Let us stretch the square in uniaxial strain, $u_x = \varepsilon_x x$
and $u_y = 0$ on its boundary, then unload it to half of the strain, and
reload it beyond. The stress is then $\sigma_{xx} = (1 - d) (\lambda + 2
\mu) \varepsilon_x$, with the Lamé constants $\lambda$ and $\mu$, and
with $d$ of the largest strain so far:

```python
import numpy as np


def stretch(x):
    return jnp.stack([x[:, 0], 0 * x[:, 1]], axis=1)


C = M.isotropic(30e3, 0.2)
law = ExpDamage(C, k0=1e-4, kf=5e-4)
path = ([0, 1, 2, 3], [0, 3e-4, 1.5e-4, 6e-4])     # the strain
pull = Dirichlet(d.boundary, stretch, amplitude=path)
an = Analysis(d, law, constraints=[pull])
times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
res = an.run(times, record={"sxx": lambda an: an.stress.mean()[0, 0],
                            "kappa": None})
E, nu = 30e3, 0.2
lam2mu = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
for t, sxx, kappa in zip(times, res["sxx"], res["kappa"]):
    eps = np.interp(t, *path)
    largest = max(np.interp(np.linspace(0, t, 301), *path))
    exact = (1 - law.damage(largest)) * lam2mu * eps
    print(f"t {t}: kappa {kappa.max():.2e}, sxx {sxx:.4f}, "
          f"closed form {exact:.4f}")
```

```text
t 0.5: kappa 1.50e-04, sxx 3.0161, closed form 3.0161
t 1.0: kappa 3.00e-04, sxx 2.2344, closed form 2.2344
t 1.5: kappa 3.00e-04, sxx 1.6758, closed form 1.6758
t 2.0: kappa 3.00e-04, sxx 1.1172, closed form 1.1172
t 2.5: kappa 3.75e-04, sxx 1.9232, closed form 1.9232
t 3.0: kappa 6.00e-04, sxx 1.2263, closed form 1.2263
```

The damage grows while the strain increases. In unloading and in the
reloading up to the largest strain so far, $\kappa$ stays, and the
stress follows the secant to the origin. The record `"kappa"` is the
field of the state entry of that name. The law is wrapped by
{class}`~fempy.materials.Implex` without further code:

```python
an = Analysis(d, M.Implex(law), constraints=[pull])
res = an.run(np.linspace(0.05, 3.0, 60),
             record={"sxx": lambda an: an.stress.mean()[0, 0]})
print(f"sxx {res['sxx'][-1]:.4f}, newton iterations {an.iterations}")
```

```text
sxx 1.2263, newton iterations 1
```

The IMPL-EX steps are linear, and each of them takes a single solve.

## Linearity

The class attribute `linearity` tells an analysis how the stress depends
on the strain. The default, `"nonlinear"`, is always correct. A law that
is `"affine"`, or `"constant"` with a constant tangent, is solved with
fewer assemblies and solves (see {mod}`fempy.linearity`). For a law with
internal variables, the linearity is that of `stress_at`. Thus
`ExpDamage` is affine, and so is its IMPL-EX, which is why the steps
above took a single solve. A wrong declaration gives wrong results, and
an analysis does not detect it. For this reason a declared linearity is
checked by {func}`fempy.linearity.check` at random strains and states:

```python
from fempy.linearity import check

check(law)                      # passes


class AffineSoftening(Softening):
    linearity = "affine"        # wrong


try:
    check(AffineSoftening(K=100.0, G0=50.0, gr=1e-3))
except AssertionError as err:
    print(err)
```

```text
AffineSoftening: declared 'affine', but its stress (flux) at a fixed state is not affine in the strain (gradient, value)
```

The check tests the points only, so a law that is affine in a part of
its domain may pass. A declared linearity is therefore also worth
comparing on a run, with an analysis whose `fastest="nonlinear"` ignores
it.

## A diffusion law

A diffusion law is a subclass of {class}`~fempy.materials.Diffusive`.
Its method `flux(g, phi, state)` takes the gradient `g` of the
potential, a 3-vector, the potential `phi` itself and the state. It
returns the flux and the new state. Let us consider a heat conduction
with a conductivity linear in the temperature, $k = k_0 (1 + b T)$:

```python
class LinearK(M.Diffusive):
    """Fourier's law, the conductivity linear in the temperature."""

    def __init__(self, k0, b):
        self.k0, self.b = k0, b

    def flux(self, g, T, state):
        return -self.k0 * (1 + self.b * T) * g, state
```

In steady conduction along a bar of length $L$, with $T = 0$ at one end
and $T = T_1$ at the other, Kirchhoff's transformation gives the
temperature in closed form. The integral $k_0 (T + b T^2 / 2)$ of the
conductivity is linear in $x$, hence

$$
T(x) = \frac{\sqrt{1 + 2 b c x} - 1}{b}, \qquad c = \frac{T_1 + b T_1^2 / 2}{L}.
$$

Let us compute the temperature at the middle of the bar, and its
derivative with respect to $b$, by fempy and by the closed form:

```python
import jax
from fempy import Heat

L, T1 = 1.0, 100.0
bar = shapes.rectangle(L, 0.1, nx=20, ny=1, etype="quad8")
ends = [Dirichlet("left", 0.0), Dirichlet("right", T1)]
middle = jnp.abs(bar.x[:, 0] - L / 2) < 1e-9


def temperature(b):
    T = Heat(bar, LinearK(1.0, b), constraints=ends).solve()
    return T[middle].mean()


def closed_form(b, x=L / 2):
    c = (T1 + b * T1**2 / 2) / L
    return (jnp.sqrt(1 + 2 * b * c * x) - 1) / b


b = 0.01
print(f"T: {temperature(b):.6f}, closed form {closed_form(b):.6f}")
print(f"dT/db: {jax.grad(temperature)(b):.4f}, "
      f"closed form {jax.grad(closed_form)(b):.4f}")
```

```text
T: 58.113883, closed form 58.113883
dT/db: 513.1670, closed form 513.1670
```

The parameter `b` is an attribute of the law, so it is traced, and the
derivative with respect to it is obtained by {func}`jax.grad` without
further code. The same conductivity can also be given by an
{class}`~fempy.materials.of`, `M.of("T", lambda T: M.Fourier(k0 * (1 +
b * T)))`, which gives the same temperatures. A class of the user's own
is preferable when the law has a state of its own, or when it is used in
many models.

## A yield surface

The law {class}`~fempy.materials.Plastic` takes any yield surface that
has a `strength` and an equivalent stress `equivalent(sig)`. Its return
mapping is then a local Newton iteration, and its consistent tangent
follows by implicit differentiation. A plastic potential needs only
`equivalent`. Let us consider the yield surface of Drucker (1949), a
function of both deviatoric invariants:

$$
\sigma_e = k \, \left( J_2^3 - c J_3^2 \right)^{1/6}, \qquad k = \left( \frac{729}{27 - 4 c} \right)^{1/6},
$$

with the second and third invariants $J_2$ and $J_3$ of the deviatoric
stress. The factor $k$ makes $\sigma_e$ the uniaxial stress, and $c = 0$
gives the surface of von Mises. A positive $c$ flattens the surface
towards that of Tresca. A yield surface is a
{class}`~fempy.pytree.Pytree` with the strength as a property:

```python
from fempy.pytree import Pytree


class Drucker(Pytree):
    """Drucker's yield surface, of J2 and J3."""

    def __init__(self, sy=None, c=0.0):
        self.sy, self.c = sy, c

    @property
    def strength(self):
        return self.sy

    def equivalent(self, sig):
        s = sig - jnp.trace(sig) / 3 * jnp.eye(3)
        J2 = 0.5 * jnp.sum(s * s) + 1e-30
        J3 = jnp.linalg.det(s)
        k = (729 / (27 - 4 * self.c)) ** (1 / 6)
        return k * jnp.sqrt(J2) * (1 - self.c * J3**2 / J2**3) ** (1 / 6)
```

The equivalent stress is written with the ratio $J_3^2 / J_2^3$, which
is bounded, and with a small number added to $J_2$. In this way it stays
smooth at zero stress, where the local iteration evaluates it at the
elastic points too. In pure shear $J_3 = 0$, so that the shear yield
stress is $\tau_y = \sigma_y \left( (27 - 4 c) / 729 \right)^{1/6}$. Let
us shear the square of steel to $\gamma = 0.006$, in perfect plasticity,
beyond the yield, and compare the stress with $\tau_y$:

```python
sy = 250.0
C = M.isotropic(200e3, 0.3)
shear = Dirichlet(d.boundary, simple_shear, amplitude=([0, 1], [0, 6e-3]))


def plateau(f):
    an = Analysis(d, M.Plastic(C, f), constraints=[shear])
    res = an.run([0.25, 0.5, 0.75, 1.0],
                 record={"tau": lambda an: an.stress.mean()[0, 1]})
    return res["tau"][-1]


for c in [0.0, 1.0, 2.0]:
    tau_y = sy * ((27 - 4 * c) / 729) ** (1 / 6)
    print(f"c = {c}: tau {plateau(Drucker(sy, c)):.4f}, "
          f"closed form {tau_y:.4f}")
print(f"von Mises: tau {plateau(M.Mises(sy)):.4f}")
dtau = jax.grad(lambda c: plateau(Drucker(sy, c)))(1.0)
print(f"d tau / dc at c = 1: {dtau:.4f}")
```

```text
c = 0.0: tau 144.3376, closed form 144.3376
c = 1.0: tau 140.5314, closed form 140.5314
c = 2.0: tau 136.1270, closed form 136.1270
von Mises: tau 144.3376
d tau / dc at c = 1: -4.0734
```

The stresses agree with $\tau_y$, and at $c = 0$ with the built-in
surface of von Mises. The derivative with respect to $c$ is that of the
closed form, $-4.0734$. The built-in surfaces add a return in closed
form (`return_map`), which replaces the local iteration, but a surface
of the user's own does not need one.

## A weak form of the user's own

Problems outside the built-in physics are given to a
{class}`~fempy.model.Model` as a *kernel*, i.e. the function of the
unknown at a Gauss point that is integrated.
{func}`~fempy.assembly.energy` takes an energy density `psi(u, gu, x,
*params)` of the value `u` and the gradient `gu` of the unknown, the
coordinates `x` of the point and the parameters. The residual and the
tangent are its first and second derivatives with respect to the values
at the nodes. Let us consider a neo-Hookean solid at large strains, in
plane strain:

$$
\psi = \frac{\mu}{2} (I_1 - 3) - \mu \ln J + \frac{\lambda}{2} (\ln J)^2, \qquad \mathbf{F} = \mathbf{I} + \nabla \mathbf{u}, \quad J = \det \mathbf{F}, \quad I_1 = \mathbf{F} : \mathbf{F} + 1.
$$

The term $1$ in $I_1$ is the out-of-plane stretch squared. In uniaxial
strain of the stretch $s$, the nominal stress is $P = \mu (s - 1/s) +
\lambda \ln s / s$. Let us stretch the square to $s = 1.5$ with its
sides on rollers:

```python
from fempy import Model
from fempy.assembly import energy


def neo_hooke(u, gu, x, mu, lam):
    F = jnp.eye(2) + gu
    J = jnp.linalg.det(F)
    I1 = jnp.sum(F * F) + 1.0
    return mu / 2 * (I1 - 3) - mu * jnp.log(J) + lam / 2 * jnp.log(J) ** 2


mu, lam, s = 1.0, 4.0, 1.5
pull = Dirichlet("right", s - 1.0, comps=0, amplitude=lambda t: t)
rollers = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
           Dirichlet("top", comps=1)]
m = Model(d, energy(neo_hooke), params=(mu, lam), vshape=(2,),
          constraints=rollers + [pull])
an = Analysis(m)
times = [0.25, 0.5, 0.75, 1.0]
res = an.run(times, record={"F": lambda an: pull.reaction.sum()})
for t, F in zip(times, res["F"]):
    st = 1 + (s - 1) * t
    exact = mu * (st - 1 / st) + lam * np.log(st) / st
    print(f"stretch {st:.3f}: force {F:.6f}, closed form {exact:.6f}")
```

```text
stretch 1.125: force 0.654895, closed form 0.654895
stretch 1.250: force 1.164059, closed form 1.164059
stretch 1.375: force 1.574138, closed form 1.574138
stretch 1.500: force 1.914574, closed form 1.914574
```

The reaction of the right side, of height 1, is the nominal stress. The
kernel replaces the materials, so that `vshape`, the shape of the
unknown at a node, is given to the model. A kernel has no state and no
results by name, such as the stress. Its parameters `params` are traced,
and the derivatives with respect to them are obtained as those of the
parameters of a law.

A weak form that is not the derivative of an energy is given by
{func}`~fempy.assembly.weak`. Its function `f(v, gv, u, gu, x, *params)`
is the integrand of the weak form, with the value `v` and the gradient
`gv` of the test function, and it must be linear in them. The residual
is its integral with each shape function as the test function, and the
tangent is the derivative of the residual. Let us consider the steady
convection and diffusion along the bar, $-k u'' + a u' = 0$, with $u =
0$ at $x = 0$ and $u = 1$ at $x = L$. Its weak form is

$$
\int_\Omega \left( k \, \nabla v \cdot \nabla u + v \, a \frac{\partial u}{\partial x} \right) dV = 0.
$$

The convection term makes the tangent unsymmetric, so that the form is
not the derivative of any energy. The solution is

$$
u(x) = \frac{\exp(\mathrm{Pe} \, x / L) - 1}{\exp(\mathrm{Pe}) - 1},
$$

with the Péclet number $\mathrm{Pe} = a L / k$. Let us compare it with
fempy at two Péclet numbers, together with the derivative with respect
to the velocity $a$:

```python
from fempy.assembly import weak


def convection_diffusion(v, gv, u, gu, x, k, a):
    return k * jnp.dot(gv, gu) + v * a * gu[0]


ends = [Dirichlet("left", 0.0), Dirichlet("right", 1.0)]
x = bar.x[:, 0]


def solution(a, k=1.0):
    m = Model(bar, weak(convection_diffusion), params=(k, a), vshape=(),
              constraints=ends)
    return m.solve()


def profile(a, x, k=1.0):
    Pe = a * L / k
    return (jnp.exp(Pe * x / L) - 1) / (jnp.exp(Pe) - 1)


for a in [1.0, 10.0]:
    error = jnp.abs(solution(a)[:] - profile(a, x)).max()
    print(f"Pe = {a * L:g}: largest error {error:.1e}")
near_end = jnp.abs(x - 0.9 * L) < 1e-9
du = jax.grad(lambda a: solution(a)[near_end].mean())(10.0)
print(f"du/da at x = 0.9 L: {du:.6f}, "
      f"closed form {jax.grad(profile)(10.0, 0.9 * L):.6f}")
```

```text
Pe = 1: largest error 2.5e-08
Pe = 10: largest error 1.1e-04
du/da at x = 0.9 L: -0.036748, closed form -0.036761
```

Here `vshape=()` makes the unknown a scalar. At the larger Péclet number
the solution has a boundary layer at the outflow end, which the mesh
resolves less accurately. The linear solver detects the unsymmetric
tangent by itself, so that nothing has to be declared. The derivative
with respect to the velocity agrees with that of the closed form to
within the error of the mesh.

## Rules for the objects of the user's own

The laws, the yield surfaces and the models are pytrees, i.e. objects
whose arrays JAX traces (see {class}`~fempy.pytree.Pytree`). Their
attributes are traced, except those named in the class attribute
`_static`. This is why the parameters of the laws above were
differentiated without further code. The leaves of a law are its
attributes, in the order of their names:

```python
print(jax.tree_util.tree_leaves(Softening(K=100.0, G0=50.0, gr=1e-3)))
```

```text
[50.0, 100.0, 0.001]
```

The following rules then apply to the classes of the user's own:

- The numerical parameters are attributes, so that they are traced. The
  options that change the computation itself, e.g. a string or a number
  of terms, are named in `_static`, as `_static = ("mode",)`. Their
  change compiles the model again.
- The constants are class attributes, which are not traced, e.g. the
  tables of a law.
- The methods are traced as well. Python's `if` on a traced value is not
  allowed, and `jnp.where` chooses between the branches instead.
- All the branches of a `jnp.where` are computed, together with their
  derivatives. They must therefore be finite everywhere, also where they
  are not chosen. A square root, a logarithm or a power below one is
  kept away from zero, as in `ExpDamage` and `Drucker` above.
- The methods do not change the object. The new state is returned, not
  stored.

The rules of the functions that are differentiated, e.g. the parameters
that reach the model through the arguments of its parts, are given in
[Writing differentiable
functions](derivatives.md#writing-differentiable-functions).

## See also

- {class}`~fempy.materials.Solid`, {class}`~fempy.materials.Diffusive`,
  {class}`~fempy.materials.Plastic`, {mod}`fempy.linearity`,
  {func}`~fempy.assembly.energy`, {func}`~fempy.assembly.weak` and
  {class}`~fempy.pytree.Pytree` in the API reference.
- [Plasticity](../theory/laws/plasticity.md) and [Regularizations in
  time](../theory/laws/regularization.md) on the theory pages: the
  return mapping, its tangent, IMPL-EX and the delayed laws.
- The built-in laws in the source of {mod}`fempy.materials`, which are
  written in the same way.
