# Damage and fatigue

Quasi-brittle materials, such as concrete or rock, gradually lose their
stiffness and strength as microcracks grow in them. This process is
described in fempy by the laws {class}`~fempy.materials.Damage` and
{class}`~fempy.materials.AnisotropicDamage`. In the former the damage is
a scalar, and in the latter it is a tensor. In both laws the damage is
driven by an equivalent strain, which may be local or nonlocal. It grows
by softening when the strength is exceeded and, if a fatigue law is
given, also under repeated loadings below the strength. In what follows,
the isotropic law is presented first. Then the equivalent strains, the
softening and its regularization are discussed. Next, the anisotropic
law is described, and finally the fatigue is considered. The notation
follows [Notation and conventions](../notation.md).

## Isotropic damage

Let $d$ denote the scalar damage. It reduces the stiffness uniformly, so
that the stress is given by:

$$
\boldsymbol{\sigma} = (1 - d) \, \mathbb{C} : \boldsymbol{\varepsilon}.
$$ (dm-stress)

The damage is driven by an equivalent strain $e$, which is a scalar
measure of the strain (see [](#equivalent-strains)). More precisely, it
depends on the history of the equivalent strain:

$$
\kappa = \max_{\xi \le t} e(\xi),
$$ (dm-history)

i.e. on the largest equivalent strain reached so far. In a step, this
means that $\kappa = \max(\kappa_n, e)$. The damage combines the damage
of softening, $d_s(\kappa)$ (see [](#softening)), and the damage of
fatigue, $d_f$ (see [](#fatigue)), as follows:

$$
d = 1 - (1 - d_s)(1 - d_f), \qquad d \le d_{max},
$$ (dm-combined)

where $d_{max}$, which is slightly below one, keeps a residual
stiffness. The damage is secant. This means that on unloading the stress
returns to zero together with the strain, and the cracks close. The
volume opened by the cracks is the positive part of the inelastic
strain:

$$
v_c = \operatorname{tr} \langle \boldsymbol{\varepsilon}
- \mathbb{C}^{-1} : \boldsymbol{\sigma} \rangle
= d \operatorname{tr} \langle \boldsymbol{\varepsilon} \rangle,
$$ (dm-crack)

where $\langle \cdot \rangle$ denotes the positive part of a tensor,
i.e. of its principal values. This crack volume is kept in the state.
Other physics can read it as `"u.crack"`, and the damage as
`"u.damage"`, e.g. to describe a permeability that grows with the
cracks. The symbols correspond to the arguments and the state of the law
as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbb{C}$ | `C` | the stiffness of the undamaged material |
| $\kappa_0$ | `kappa0` | the equivalent strain at the strength |
| $\alpha$, $\beta$ | `alpha`, `beta` | the share of the strength lost and the rate of the softening |
| $e$ | `e` | the nonlocal equivalent strain, by default local |
| $k$, $\nu$ | `k`, `nu` | the parameters of the local equivalent strain |
| | `fatigue` | the fatigue law, by default none |
| $d_{max}$ | `dmax` | the largest damage |
| $\kappa$ | state `"kappa"` | the history of $e$ |
| $e_n$, $e_{rev}$ | state `"e_old"`, `"e_rev"` | the equivalent strain at the last step and at the last reversal |
| $d_f$ | state `"fatigue"` | the fatigue damage |
| $d$ | state `"damage"` | the damage |
| $v_c$ | state `"crack"` | the crack volume |

At a fixed damage, the stress {eq}`dm-stress` is linear in the strain.
Thus the damage is the internal variable of the law, and the law is of
the linearity "affine" (see {mod}`fempy.linearity`). This property is
used by the regularizations in time (see [](#related-laws)).

## Equivalent strains

The local equivalent strain of the law is the modified von Mises strain
of de Vree et al.{footcite:p}`devree1995`
({func}`~fempy.materials.equivalent_strain`). It is given by:

$$
e = \frac{k - 1}{2 k (1 - 2 \nu)} I_1 + \frac{1}{2 k}
\sqrt{\left( \frac{k - 1}{1 - 2 \nu} I_1 \right)^2
+ \frac{12 k}{(1 + \nu)^2} J_2},
$$ (dm-devree)

where $I_1 = \operatorname{tr} \boldsymbol{\varepsilon}$ is the trace of
the strain and $J_2$ is the second invariant of its deviator. The
parameter $k$ is the ratio of the compressive to the tensile strength.
When $\nu$ is equal to Poisson's ratio of the material, a uniaxial
stress gives $e$ equal to the strain along the stress in tension, and to
$1/k$ of this strain in compression. For $k = 1$ the measure is
symmetric, i.e. $e = \sqrt{3 J_2} / (1 + \nu)$.

The equivalent strain of Mazars{footcite:p}`mazars1986`
({func}`~fempy.materials.tensile_strain`) takes into account only the
tensile principal strains:

$$
e = \sqrt{\textstyle\sum_i \langle \varepsilon_i \rangle^2}.
$$ (dm-mazars)

Thus a compression damages the material through its lateral tension.
Unlike in Eq. {eq}`dm-devree`, this damage is not offset by the
compression of the volume. Both measures have a finite derivative at
zero strain, and either of them can be used as the source of the
nonlocal strain described below.

## Softening

When the strength is exceeded, i.e. for $\kappa > \kappa_0$, the damage
follows the exponential softening of Peerlings et
al.{footcite:p}`peerlings1996`
({meth}`~fempy.materials.Damage.softening`):

$$
d_s = 1 - \frac{\kappa_0}{\kappa} \left( 1 - \alpha
+ \alpha \, \mathrm{e}^{-\beta (\kappa - \kappa_0)} \right).
$$ (dm-softening)

Below the strength, $d_s = 0$. In uniaxial tension, on the envelope
where $e = \kappa$, the stress is thus given by:

$$
\sigma = E \kappa_0 \left( 1 - \alpha + \alpha \,
\mathrm{e}^{-\beta (\kappa - \kappa_0)} \right).
$$ (dm-envelope)

The stress falls from the tensile strength $f_t = E \kappa_0$ to the
residual value $(1 - \alpha) f_t$, at a rate controlled by $\beta$.
However, a local softening law is mesh dependent. The strain localizes
in a single row of elements, and the energy dissipated by the fracture
vanishes as the elements become smaller.

## Gradient damage

The mesh dependence is removed by a nonlocal equivalent strain. In the
gradient formulation of Peerlings et al.{footcite:p}`peerlings1996`, the
nonlocal equivalent strain is the field $e$ that solves the following
problem:

$$
e - \ell^2 \nabla^2 e = \tilde{e}(\boldsymbol{\varepsilon})
\quad \text{in } \Omega, \qquad
\nabla e \cdot \mathbf{n} = 0 \quad \text{on } \partial\Omega,
$$ (dm-gradient)

where $\tilde{e}$ is a local equivalent strain, given by Eq.
{eq}`dm-devree` or {eq}`dm-mazars`, and $\ell$ is the internal length,
which controls the width of the damage zone. In fempy, $e$ is a separate
field. It is the unknown of a {class}`~fempy.model.Diffusion` model with
the law {class}`Fick(ℓ²) <fempy.materials.Fick>` and a
{class}`~fempy.model.Reaction` with the coefficient equal to one. This
reaction drives $e$ towards $\tilde{e}$, which is read from the strain
of the solid by an {class}`~fempy.materials.of`. The weak form of the
problem, with a test function $v$, is:

$$
\int_\Omega \left( \ell^2 \nabla e \cdot \nabla v
+ (e - \tilde{e}) \, v \right) dV = 0,
$$ (dm-gradient-weak)

and its natural boundary condition is that of Eq. {eq}`dm-gradient`. The
damage law, in turn, reads the field through its argument `e`, and the
two fields are solved together by {class}`~fempy.coupling.Coupled`. Past
the peak of the load, the staggered iterations converge too slowly. The
monolithic scheme described in [Coupled
fields](../methods/coupling.md#monolithic-scheme) is then used.

## Anisotropic damage

In {class}`~fempy.materials.AnisotropicDamage`, the damage is a
symmetric tensor $\mathbf{D}$. Its eigenvalues are the damage across its
principal planes. The stress is given by:

$$
\boldsymbol{\sigma} = \boldsymbol{\Phi} \left( \mathbb{C} :
(\boldsymbol{\Phi} \boldsymbol{\varepsilon} \boldsymbol{\Phi}) \right)
\boldsymbol{\Phi}, \qquad
\boldsymbol{\Phi} = (\mathbf{I} - \mathbf{D})^{1/4}.
$$ (dm-aniso)

At a fixed damage, this stress is the derivative of the energy $W =
\tfrac{1}{2} \tilde{\boldsymbol{\varepsilon}} : \mathbb{C} :
\tilde{\boldsymbol{\varepsilon}}$, where
$\tilde{\boldsymbol{\varepsilon}} = \boldsymbol{\Phi}
\boldsymbol{\varepsilon} \boldsymbol{\Phi}$ is the effective strain.
Therefore the secant stiffness is symmetric. A damage $\mathbf{D} = d
\mathbf{I}$ gives $\boldsymbol{\Phi} = (1 - d)^{1/4} \mathbf{I}$, and
thus Eq. {eq}`dm-stress` is recovered.

The damage grows along the tensile principal strains. Their directions
are described by the tensor:

$$
\mathbf{M} = \sum_i \frac{\langle \varepsilon_i \rangle}
{\varepsilon_{max}} \, \mathbf{m}_i \otimes \mathbf{m}_i,
$$ (dm-directions)

where $\varepsilon_i$ are the principal strains, $\mathbf{m}_i$ are
their directions and $\varepsilon_{max}$ is the largest of them. Thus
the equivalent strain $e$ acts in full along the most stretched
direction, and in proportion to their strains along the other tensile
ones. The history of the loading is a tensor as well, denoted by
$\mathbf{K}$, which takes the place of $\kappa$ of Eq. {eq}`dm-history`.
In each step it grows by the part of $e \mathbf{M}$ that exceeds it:

$$
\mathbf{K} \leftarrow \mathbf{K} + \langle e \mathbf{M} - \mathbf{K}
\rangle.
$$ (dm-aniso-history)

If the principal directions do not rotate, $\mathbf{K}$ and $\mathbf{M}$
are coaxial, and Eq. {eq}`dm-aniso-history` keeps the largest strain of
each direction separately, i.e. $K_i = \max(K_i, e M_i)$, where $K_i$
and $M_i$ are the principal values of $\mathbf{K}$ and $\mathbf{M}$.
Otherwise the new history bounds both the old one and $e \mathbf{M}$
from above, in the sense that the differences are positive semidefinite.
In either case, a direction stretched for the first time starts from the
undamaged material. The damage of the softening, $\mathbf{D}_s$, is the
tensor of the same principal directions as $\mathbf{K}$, with the
principal values $d_s(K_i)$ of Eq. {eq}`dm-softening`. The fatigue
damage $\mathbf{F}$ is also a tensor. Its increments, given by the
fatigue law (see [](#fatigue)), are added along the current tension,
i.e. $\mathbf{F} \leftarrow \mathbf{F} + \Delta d_f \, \mathbf{M}$. The
two are combined as in Eq. {eq}`dm-combined`:

$$
\mathbf{D} = \mathbf{I} - (\mathbf{I} - \mathbf{D}_s)^{1/2}
(\mathbf{I} - \mathbf{F}) (\mathbf{I} - \mathbf{D}_s)^{1/2}.
$$ (dm-aniso-combined)

This tensor is symmetric, and along the common principal directions of
$\mathbf{D}_s$ and $\mathbf{F}$ it reduces to Eq. {eq}`dm-combined`. The
eigenvalues of $\mathbf{F}$ and $\mathbf{D}$ are capped at $d_{max}$.
Thus a uniaxial tension damages only its own axis, by the damage of the
isotropic law. A uniaxial compression, on the other hand, damages the
lateral directions, i.e. the cracks open parallel to the load. As a
result, an isotropic material becomes anisotropic as it is damaged. A
tension turned to another direction later finds this direction
undamaged, so that its stiffness and its strength are those of the
virgin material. The crack volume is given by Eq. {eq}`dm-crack` with
the stress {eq}`dm-aniso`. The damage tensor is the internal variable of
the law, with the state entry `"damage"`. It is computed in each step
from the records $\mathbf{K}$ and $\mathbf{F}$, with the entries
`"kappa"` and `"fatigue"`. The other state entries are the same as in
{class}`~fempy.materials.Damage`.

## Fatigue

A fatigue law ({class}`~fempy.materials.Fatigue`) gives the damage $d_f$
that grows under repeated loadings below the envelope. It is driven by
the nominal ratio of the stress to the strength and by the ratio of the
reloading, defined as:

$$
S = \frac{(1 - d) \, e}{\kappa_0}, \qquad
R = \frac{e_{rev}}{e} \in [0, 1],
$$ (dm-ratios)

where $d$ is the damage at the start of the step and $e_{rev}$ is the
equivalent strain at the last reversal of the loading. In uniaxial
tension $S = \sigma / f_t$, which is the applied ratio under load
control. For the anisotropic law, $d$ is the damage along the tensile
directions, i.e. $\mathbf{D} : \mathbf{M} / \operatorname{tr}
\mathbf{M}$. It should be noted that $S \le 1$ also on and beyond the
peak, since the stress on the softening envelope is at most $f_t$.

Fatigue damage is accumulated only on reloading below the previous
maximum, i.e. for $e \le \kappa$. The first loading and the new maxima
belong to the softening, so that no damage is counted twice. In the
anisotropic law, $\kappa$ is replaced by the history along the current
tension, $\mathbf{K} : \mathbf{M} / \mathbf{M} : \mathbf{M}$. A fatigue
law is defined by a function $G(S, R)$, and each step of a reloading
adds the following increment:

$$
\Delta d_f = G \big|_{\eta = \min(e, \kappa_n)}
- G \big|_{\eta = \max(e_n, e_{rev})},
$$ (dm-fatigue-step)

where $G$ is evaluated at $S$ and $R$ of Eq. {eq}`dm-ratios`, with
$\eta$ in place of $e$. At a constant damage, the increments of a
reloading form a telescoping sum. Thus a reloading from $e_{rev}$ to
$e_{max}$ adds $G(S_{max}, R) - G(S_{rev}, 1)$. In the anisotropic law,
the increment is added to the tensor of the fatigue damage along the
current tension, $\mathbf{F} \leftarrow \mathbf{F} + \Delta d_f \,
\mathbf{M}$, and enters the damage by Eq. {eq}`dm-aniso-combined`.

The semi-logarithmic S-N line of concrete
({class}`~fempy.materials.SemiLog`), after Aas-Jakobsen and after
Tepfers and Kutti{footcite:p}`tepfers1979`, is given by:

$$
S = 1 - \beta_f \, (1 - R) \log_{10} N.
$$ (dm-sn)

It gives the life of $N$ cycles between the stresses $R \sigma_{max}$
and $\sigma_{max} = S f_t$. The slope of the line is $\beta_f = 0.064$
after Aas-Jakobsen, for compression, and $0.0685$ after Tepfers and
Kutti, which also holds in tension{footcite:p}`tepfers1979b`. In fempy,
the line is interpreted as a linear decline of the residual strength.
This means that each cycle adds $(1 - S) / N$ to the damage, so that
under a constant amplitude the strength $(1 - d) f_t$ falls to the
stress $\sigma_{max}$ after $N$ cycles. This behaviour follows from the
function:

$$
G = (1 - S) \, 10^{-(1 - S) / (\beta_f (1 - R))},
$$ (dm-semilog)

which vanishes at $R = 1$, so that a cycle adds $G(S_{max}, R) = (1 - S)
/ N$. Thus a point fails when its damage reaches $1 - S$, and not one,
since the damage reduces the stiffness and the strength together. Under
a constant amplitude this happens after $N$ cycles, as in the linear
rule of Palmgren and Miner{footcite:p}`miner1945`. However, under
variable amplitudes the sum $\sum n_i / N_i$ at failure depends on the
order of the loadings. Here $n_i$ is the number of cycles of the $i$-th
amplitude, and $N_i$ is the life under this amplitude. The function $G$
grows with $S$ up to $S = 1 - \beta_f (1 - R) / \ln 10$, which
corresponds to $N = \mathrm{e} \approx 2.7$ cycles, i.e. to a static
loading. The ratio $S$ is capped at this value, so that the increments
remain non-negative. Under load control the life is equal to $N$, since
the S-N lines are obtained from load-controlled tests. Under strain
control, on the other hand, the life is longer, since the damage lowers
$\sigma / f_t$.

The power law ({class}`~fempy.materials.Power`) is given by:

$$
\frac{\mathrm{d} d_f}{\mathrm{d} S} = c \, S^m, \qquad
G = \frac{c \, S^{m + 1}}{m + 1},
$$ (dm-power)

where $c$ is the rate of the damage at the strength, i.e. at $S = 1$,
and $m$ is an exponent. Thus a cycle from $S_{min}$ to $S_{max}$ adds $c
\, (S_{max}^{m+1} - S_{min}^{m+1}) / (m + 1)$.

Two simplifications of the fatigue laws should be noted. First, $R \ge
0$, so that a compressive minimum of the cycle is counted as $R = 0$,
which overestimates the life. Second, under variable amplitudes $G$ is
added per reloading, without counting the cycles.

## Related laws

Both laws give the stress at a fixed damage,
{meth}`~fempy.materials.Damage.stress_at`, which is used by the
regularizations in time that wrap them (see [Regularizations in
time](regularization.md)). {class}`~fempy.materials.Delayed` lets the
damage lag behind its rate-independent value and relax to it within a
time $\tau$. This is a linear form of the delay damage model of Ladevèze
et al.{footcite:p}`ladeveze2000`. {class}`~fempy.materials.Implex`
extrapolates the damage from the last step, so that each step requires a
single linear solve. Both regularizations make the steps beyond the peak
solvable, where the tangent of the softening is no longer positive
definite. However, neither of them introduces a length scale. Therefore
the mesh dependence is removed only by the gradient formulation.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $d$ | damage | state `"damage"` of {class}`~fempy.materials.Damage` |
| $e$ | equivalent strain | `e` of {class}`~fempy.materials.Damage` |
| $\kappa$ | history of the equivalent strain, Eq. {eq}`dm-history` | state `"kappa"` |
| $d_s$ | damage of the softening, Eq. {eq}`dm-softening` | {meth}`~fempy.materials.Damage.softening` |
| $d_f$ | damage of the fatigue | state `"fatigue"` |
| $d_{max}$ | largest damage | `dmax` |
| $v_c$ | crack volume, Eq. {eq}`dm-crack` | state `"crack"` |
| $\kappa_0$ | equivalent strain at the strength | `kappa0` |
| $\alpha$, $\beta$ | share of the strength lost and rate of the softening | `alpha`, `beta` of {class}`~fempy.materials.Damage` |
| $k$ | ratio of the compressive to the tensile strength | `k` of {class}`~fempy.materials.Damage` and {func}`~fempy.materials.equivalent_strain` |
| $\nu$ | Poisson's ratio in the equivalent strain, Eq. {eq}`dm-devree` | `nu` of {class}`~fempy.materials.Damage` and {func}`~fempy.materials.equivalent_strain` |
| $e_n$, $e_{rev}$ | equivalent strain at the last step and at the last reversal | state `"e_old"`, `"e_rev"` |
| $I_1$, $J_2$ | trace of the strain and second invariant of its deviator | |
| $\varepsilon_i$, $\varepsilon_{max}$ | principal strains and the largest of them | |
| $\sigma$ | uniaxial stress | |
| $f_t$ | tensile strength, $E \kappa_0$ | |
| $\ell$ | internal length | `D` of {class}`~fempy.materials.Fick`, equal to $\ell^2$ |
| $\tilde{e}$ | local equivalent strain, Eqs. {eq}`dm-devree` and {eq}`dm-mazars` | {func}`~fempy.materials.equivalent_strain`, {func}`~fempy.materials.tensile_strain` |
| $v$ | test function | |
| $\mathbf{D}$ | damage tensor | state `"damage"` of {class}`~fempy.materials.AnisotropicDamage` |
| $\boldsymbol{\Phi}$ | $(\mathbf{I} - \mathbf{D})^{1/4}$, Eq. {eq}`dm-aniso` | |
| $W$ | strain energy at a fixed damage | |
| $\tilde{\boldsymbol{\varepsilon}}$ | effective strain | |
| $\mathbf{M}$, $M_i$ | tensor of the tensile directions, Eq. {eq}`dm-directions`, and its principal values | |
| $\mathbf{m}_i$ | principal directions of the strain | |
| $\mathbf{K}$, $K_i$ | history tensor, Eq. {eq}`dm-aniso-history`, and its principal values | state `"kappa"` of {class}`~fempy.materials.AnisotropicDamage` |
| $\mathbf{D}_s$ | damage tensor of the softening | |
| $\mathbf{F}$ | fatigue damage tensor | state `"fatigue"` of {class}`~fempy.materials.AnisotropicDamage` |
| $S$, $R$ | ratio of the stress to the strength and ratio of the reloading, Eq. {eq}`dm-ratios` | `S`, `R` of {meth}`SemiLog.life <fempy.materials.SemiLog.life>` |
| $G$ | function of a fatigue law | `G` of {class}`~fempy.materials.Fatigue` |
| $\beta_f$ | slope of the S-N line, Eq. {eq}`dm-sn` | `beta` of {class}`~fempy.materials.SemiLog` |
| $N$ | life, i.e. the number of cycles to failure | {meth}`SemiLog.life <fempy.materials.SemiLog.life>` |
| $n_i$, $N_i$ | number of cycles of the $i$-th amplitude and life under it | |
| $c$, $m$ | rate at the strength and exponent of the power law | `c`, `m` of {class}`~fempy.materials.Power` |
| $\tau$ | relaxation time of the delayed damage | `tau` of {class}`~fempy.materials.Delayed` |
| $\omega$ | wavenumber of a source of Eq. {eq}`dm-gradient` | |

## Verification

The laws are verified by the tests in `fempy/tests/test_damage.py` and
`fempy/tests/test_anisotropic.py`. The following problems are
considered:

- The equivalent strains are checked in uniaxial tension and
  compression, together with their finite derivatives at zero strain.
- The gradient equation {eq}`dm-gradient` is compared with the
  closed-form solution $e = \cos(\omega x) / (1 + \ell^2 \omega^2)$ for
  the source $\cos(\omega x)$ with the wavenumber $\omega$.
- The softening {eq}`dm-envelope` is checked in uniaxial strain.
- A bar with a weak element is pulled beyond the peak. With the local
  law the strain localizes in one element and the force depends on the
  mesh, while with the gradient law it does not.
- The fatigue under strain cycles is compared with Eq.
  {eq}`dm-fatigue-step`, and the life under load control with Eq.
  {eq}`dm-sn`. Moreover, the counting only on reloading below the
  envelope, the power law and the anisotropic law are checked. The
  derivative of the fatigue damage with respect to $\beta_f$ is compared
  with finite differences.
- For the anisotropic law, the isotropic limit is checked first, i.e. an
  isotropic history gives the isotropic law. Then a uniaxial tension is
  shown to damage only its own axis, by the damage of the isotropic law,
  also with the softening and the fatigue acting together. A tension
  turned through a right angle is shown to start from the undamaged
  material, with and without fatigue, while the isotropic law is
  weakened from the start. The history is shown to keep the largest
  strain of each direction for coaxial steps, and to bound the old
  history and $e \mathbf{M}$ otherwise. The tangent at a history turned
  against the strain is compared with finite differences. Finally, a
  compression is shown to cause cracks parallel to the load.
- {doc}`/examples/anisotropic_damage` pulls a material along $x$ beyond
  its strength and then along $y$. The stresses of both laws are
  compared with the closed-form solution, and the stiffness left in each
  direction is shown.
- The relaxation of {class}`~fempy.materials.Delayed` and the steps of
  {class}`~fempy.materials.Implex` are checked (see [Regularizations in
  time](regularization.md#verification)).

## References

```{footbibliography}
```
