# naolab

Python tools for numerical atomic orbitals and response calculations with ABACUS LCAO ground states.

- [Atomic orbital integrals](ao/README.md) for overlap, kinetic energy, pseudopotentials, position, densities and forces with [pyabacus-int](pyabacus-int).
- [Linear-response TDDFT](lr/README.md) for singlet excitations at zero and finite momentum, exciton symmetry and analytic excited-state forces.
- [Velocity matrices](lr/README.md#velocity-matrices) in the atomic orbital and Kohn-Sham bases, with LibRPA export.
- [Density functional perturbation theory](dfpt/README.md) for phonons and electron-phonon coupling at a chosen wave vector.
- [Exact exchange](pylri/README.md) and its derivatives with LibRI.
- [Semilocal exchange-correlation kernels](xc/README.md) with Libxc and [linear and eigenvalue solvers](linalg/README.md) for response equations.
