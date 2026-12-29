# naolab

Python tools for numerical atomic orbitals, ground-state DFT and response calculations.

- [Atomic orbital integrals](ao/README.md) for overlap, kinetic energy, pseudopotentials, position, densities and forces with [pyabacus-int](https://github.com/maki49/pyabacus-int).
- [Ground-state DFT](dft/README.md) for LDA, PBE, HF, PBE0, HSE and range-separated hybrid energies and analytic forces from ABACUS inputs. Supports collinear and noncollinear magnetism, [spin–orbit coupling](dft/examples/si-soc), multiple k points, [magnetic symmetry and real-space exchange reduction](dft/SYMMETRY.md), MPI, OpenMP and optional CUDA grid integrals. [Scope and priorities](dft/ROADMAP.md)
- [Fixed-cell relaxation](relax/README.md) with ASE for DFT and TDA, including space-group projection, excited-state tracking, multiplet averages and Jahn–Teller distortion searches.
- [Linear-response TDDFT](lr-mbpt/README.md) for singlet and spin-conserving excitations at zero and finite momentum, magnetic little-group decomposition and analytic excited-state forces.
- [G₀W₀ and static BSE](lr-mbpt/BSE.md) for scalar and two-component SOC states, with pyabacus RI integrals, LibRPA, LibBSE and finite-momentum excitons.
- [Velocity matrices](lr-mbpt/README.md#velocity-matrices) in the atomic orbital and Kohn-Sham bases, with LibRPA export.
- [Exciton polaritons](qed/README.md) in a photon-number basis at zero or finite momentum and in the real Gamma-point electron-photon Casida equation.
- [Self-trapped excitons](ste/README.md) from finite-momentum TDA roots and phonons, including relaxation energies, Stokes shifts, displacements and carrier densities.
- [Density functional perturbation theory](dfpt/README.md) for phonons and electron-phonon coupling at a chosen wave vector, including [nonmagnetic SOC](dfpt/examples/si-soc). LR-TDA and DFPT can read [SCF arrays in memory](dft/README.md#内存接口).
- [Periodic grids and electrostatics](periodic/README.md) for reciprocal meshes, lattice images, distributed FFTs, Hartree fields and Ewald sums.
- [RI integrals and low-rank exchange](ri/README.md) shared by [atomic orbitals](ao/README.md) and [symmetry-adapted bases](symbasis/README.md).
- [Exact exchange](pybind11/README.md), forces and stress with LibRI or [LibGDLA](pybind11/LIBGDLA.md).
- [Semilocal exchange-correlation kernels](xc/README.md) with Libxc and [linear and eigenvalue solvers](linalg/README.md) for response equations.
