# Verification

Studies that check fempy's results against closed-form solutions and
published ones, over their parameters (the models, the meshes, the
methods). Each script prints its results next to the references; the
options are given on the command line (see each script's docstring).
Run from the repository's root, e.g.:

    python verification/footing.py 30 1 mc

| script | the problem | the references |
|---|---|---|
| `footing.py` | bearing capacity of a strip footing on cohesive-frictional soil (Drucker-Prager, Mohr-Coulomb; associated or not; weightless or with its weight; newton or IMPL-EX) and its derivative with respect to the friction angle | Prandtl's c N_c and its derivative; Terzaghi's superposition with Martin's (2005) N_gamma |
| `footing_clay.py` | the load rate and the bearing capacity of a strip footing on clay: Biot's consolidation with Mohr-Coulomb plasticity on the effective stress | the undrained (Tresca, Davis & Booker 1973) and the drained capacity; the rate ranges of Finnie & Randolph (1994) |
| `slope.py` | factor of safety of a slope by strength reduction (Drucker-Prager, associated or not; IMPL-EX to the collapse) | Griffiths & Lane (1999): F = 1.4; Bishop and Morgenstern's charts: 1.38 |
| `sve_size.py` | size convergence of the apparent conductivity of random voxel cells under each kind of boundary conditions | Huet's partition theorem (the bounds); example 2 of Wojciechowski (SGEM 2023) |

The short examples in [examples](../examples) show single cases of some
of these.
