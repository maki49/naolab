"""Harmonic force response and mass-normalized electron–phonon matrix elements."""
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from pyabacus.ModuleGint import GridIntegrator, LocalIonicPotential
from scipy.constants import physical_constants

from ao import density as ao_density, fvl, pack_density, two_center_force
from electrostatics import ion_force
from linalg import hermitian_eigenpairs
from xc.fields import LocalXC
from xc.core import CoreCharge
from .fields import FourierGrid
from .symmetry import cell_operations, displaced_operations, orbital_map


def folded_kpoints(kpoints, repeat):
    """Supercell k representatives and the primitive-to-supercell index map."""
    reps, group = [], []
    for point in kpoints * repeat:
        for i, representative in enumerate(reps):
            diff = point - representative
            if np.max(abs(diff-np.rint(diff))) < 5e-8:
                break
        else:
            i = len(reps)
            reps.append(point-np.rint(point))
        group.append(i)
    return np.array(reps), np.asarray(group)


class Supercell:
    """Fold density matrices and unfold operators with the same Bloch phases."""
    def __init__(self, g, repeat):
        self.g, self.repeat = g, repeat
        cells = np.array(list(product(*(range(n) for n in self.repeat))))
        self.cells = cells
        self.sites = (g.sites[None, :, :] + (cells @ g.lattice)[:, None, :]).reshape(-1, 3)
        self.species = g.species * len(cells)
        self.lattice = self.repeat[:, None]*g.lattice
        # At fixed supercell k, Fourier-transform the primitive density matrix onto cell pairs.
        # Weights are embedded in the matrices, including when several supercell k points remain.
        self.super_k, self.groups = folded_kpoints(g.k, self.repeat)
        self.bloch = np.exp(2j*np.pi*(g.k @ cells.T))

    def fold(self, blocks, partner):
        g = self.g
        npol = 2 if g.spinor else 1
        nao = len(g.ints.atoms)
        n = npol*len(self.cells)*nao
        result = np.zeros((len(self.super_k), n, n), complex)
        for k, K in enumerate(partner):
            phase = self.bloch[K, :, None] * self.bloch[k].conj()
            # Each supercell axis is (spin, cell, spatial AO), as in two_center_force.
            block = blocks[k].reshape(npol, nao, npol, nao)
            folded = np.einsum("ij,satb->siatjb", phase, block, order="C")
            result[self.groups[k]] += g.weights[k]*folded.reshape(n, n)
        return result

    def unfold(self, matrices, partner):
        """Project scalar operators onto (k+q,k), without any k weights."""
        n = len(self.cells)
        nao = len(self.g.ints.atoms)
        blocks = matrices.reshape(len(self.super_k), n, nao, n, nao)
        return np.array([np.einsum("i,iajb,j->ab", self.bloch[K].conj(), blocks[self.groups[k]],
                                    self.bloch[k])/n for k, K in enumerate(partner)])


def force_repeat(q, max_cells):
    """Diagonal period. Limit the volume only on a cell actually built."""
    if max_cells < 1:
        raise ValueError("Force supercell limit must be positive")
    fractions = [Fraction(x).limit_denominator(max_cells) for x in q]
    repeat = np.array([x.denominator for x in fractions])
    if np.max(abs(q-np.array([float(x) for x in fractions]))) > 2e-8:
        raise ValueError(f"Force evaluation needs a commensurate diagonal supercell within {max_cells} cells")
    return repeat


class ForceResponse(Supercell):
    """Differentiate the KS force along the DFPT tangent (R,P,W); no displaced SCF."""
    def __init__(self, wave, max_cells=64):
        self.wave, g = wave, wave.g
        repeat = force_repeat(wave.q, max_cells)
        if prod(map(int, repeat)) > max_cells:
            raise ValueError(f"Force evaluation needs a commensurate diagonal supercell within {max_cells} cells")
        super().__init__(g, repeat)
        self.phase = np.exp(2j*np.pi*(self.cells @ wave.q))
        self.self_inverse = np.max(abs(2*wave.q-np.rint(2*wave.q))) < 2e-8
        self.charges = np.tile(g.charges, len(self.cells))
        self.mesh = tuple(self.repeat*g.mesh)
        self.fft = FourierGrid(self.mesh, self.lattice, g.cutoff, np.zeros(3))
        self.p = np.array([self.fold(ch.p, np.arange(len(g.k))) for ch in g.channels])
        self.w = np.array([self.fold(ch.w, np.arange(len(g.k))) for ch in g.channels])
        self.core = (CoreCharge(self.fft, abs(np.linalg.det(self.lattice)), g.upf, g.rcut)
                     if g.nlcc else None)

    def force(self, sites, p, w, *, operations=()):
        g = self.g
        if g.nchannels == 1 and p.ndim == 3:
            p, w = p[None], w[None]
        grid = GridIntegrator(self.lattice, sites, self.species, g.basis, self.mesh)
        offsets = np.cumsum([0]+[len(g.tables.orbitals[it]) for it in self.species])
        packed = [pack_density(grid, block, offsets, kpoints=self.super_k) for block in g.charge_matrix(p)]
        rho = np.array([ao_density(grid, dm, symmetric=True, packed=True) for dm in packed])
        for r, ch in zip(rho, g.channels):
            if ch.ne:
                r *= ch.ne*len(self.cells)/(grid.grid_weight*r.sum())
        total = rho.sum(axis=0)
        ions = LocalIonicPotential(self.lattice, sites, self.species, self.mesh, g.upf,
                                   g.cutoff, pseudo_rcut=g.rcut)
        core = self.core.density(sites, self.species) if self.core is not None else 0.
        xc = LocalXC(rho+core/g.nchannels, self.fft, g.functional, g.libxc, alpha=g.alpha)
        common = ions.field + self.fft.hartree(total).real.reshape(self.mesh)
        force = ion_force(self.lattice, sites, self.charges) + ions.force(total)
        if len(operations) > 1:
            from lr.domain import GridDomain
            from symbasis.derivatives import symmetric_grid_forces
            from symbasis.grid import GridOrbits
            orbits = GridOrbits(GridDomain(self.mesh), operations, np.zeros(3))
            # The folded density already includes the k weights.
            terms = [(common+xc.v[0], p[0], np.ones(len(operations)))]
            reduced, = symmetric_grid_forces(orbits, operations, grid, self.super_k,
                                             np.ones(len(self.super_k)), terms)
            force += reduced
        else:
            for vxc, dm in zip(xc.v, packed):
                force += fvl(grid, common+vxc, dm, packed=True)
        if self.core is not None:
            force += self.core.force(sites, self.species, xc.v.mean(axis=0))
        if g.alpha:
            from .exchange import Fock
            exx = Fock(g, self.lattice, sites, self.species, self.super_k, derivatives=True,
                       low_rank_exchange=self.wave.low_rank_exchange)
            force += exx.force(p[0]*len(self.super_k), operations=operations)
        return force + two_center_force(g.tables, self.lattice, sites, self.species, self.super_k,
                                        p.sum(axis=0), w.sum(axis=0))

    def _reverse(self, atom, axis, response, plus):
        """Transform the positive-step force when the entire tangent reverses."""
        # A primitive translation with phase -1 reverses every folded tangent.
        opposite = np.flatnonzero(abs(self.phase+1) < 1e-10)
        if len(opposite):
            src = (self.cells-self.cells[opposite[0]]) % self.repeat
            order = np.ravel_multi_index(src.T, self.repeat)
            return plus.reshape(len(self.cells), -1, 3)[order].reshape(-1, 3)

        for action in cell_operations(self.wave, self, atom, axis):
            if action.character != -1:
                continue
            op = action.primitive
            u = orbital_map(op, self.g.k)
            phase = np.exp(-2j*np.pi*(self.wave.q @ action.translation))
            left, right = phase*u[self.wave.partner], u.conj().swapaxes(-1, -2)
            if all(np.allclose(left @ d @ right, -d[op.targets], atol=1e-6, rtol=1e-6)
                   for d in (response.dp, response.dw)):
                minus = np.empty_like(plus)
                minus[action.perm] = plus @ op.q.T
                return minus
        return None

    def column(self, atom, axis, response, step):
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Force differentiation step must be finite and positive (Bohr)")
        def cosine(blocks):
            folded = np.array([self.fold(d, self.wave.partner) for d in self.g.split(blocks)])
            return (folded + folded.conj().swapaxes(-1, -2))/2
        dp, dw = cosine(response.dp), cosine(response.dw)
        u = np.zeros((len(self.cells), len(self.g.sites), 3))
        u[:, atom, axis] = self.phase.real
        u = u.reshape(-1, 3)
        operations = ()
        if self.wave.symmetry_derivatives:
            operations = displaced_operations(self.wave, self, atom, axis, dp[0])
        plus = self.force(self.sites + step*u, self.p + step*dp, self.w + step*dw, operations=operations)
        minus = self._reverse(atom, axis, response, plus) if self.wave.little_group else None
        if minus is None:
            minus = self.force(self.sites - step*u, self.p - step*dp, self.w - step*dw, operations=operations)
        df = (plus-minus).reshape(len(self.cells), -1) / (2*step)
        scale = 1 if self.self_inverse else 2
        return -scale * (self.phase.conj() @ df) / len(self.cells)


def inverse_sqrt_mass(masses):
    """One inverse square root per Cartesian displacement, in electron masses."""
    masses = np.asarray(masses, dtype=float)
    if masses.ndim != 1 or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("Atomic masses must be finite and positive")
    mass_au = np.repeat(masses, 3) * physical_constants["atomic mass constant"][0] / physical_constants["electron mass"][0]
    return 1/np.sqrt(mass_au)


def phonon_modes(phi, masses, vertices, frequency_floor=1e-6):
    """phi in Ry/Bohr², masses in u, D in Ry/Bohr; omega in Hartree, g in Ry."""
    if not np.isfinite(frequency_floor) or frequency_floor < 0:
        raise ValueError("Frequency floor must be finite and nonnegative (atomic units)")
    inv = inverse_sqrt_mass(masses)
    n = len(inv)
    if phi.shape != (n, n) or vertices.ndim not in (4, 5) or vertices.shape[0] != n:
        raise ValueError("Expected 3 Cartesian perturbations per atomic mass")
    if not np.allclose(phi, phi.conj().T, atol=1e-12, rtol=0):
        raise ValueError("Mode projection requires Hermitian force constants")
    dynamical = (inv[:, None] * phi * inv) / 2  # Ry to Hartree
    omega2, modes, _ = hermitian_eigenpairs(dynamical, n, method="eigh")
    roundoff = len(omega2)*np.finfo(float).eps*np.max(abs(omega2))
    omega2[abs(omega2) <= roundoff] = 0.
    omega = np.sign(omega2)*np.sqrt(abs(omega2))
    valid = omega > frequency_floor
    coupling = np.full((len(omega), *vertices.shape[1:]), np.nan + 0j)
    displacement = (modes[:, valid] * inv[:, None]) / np.sqrt(2*omega[valid])
    coupling[valid] = np.tensordot(displacement.T, vertices, axes=1)
    return dynamical, omega2, omega, modes, valid, coupling
