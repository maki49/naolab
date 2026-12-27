"""Pulay vertices in an equilibrium KS frame, for real scalar supercell displacements."""
from functools import cached_property

import numpy as np
from scipy.linalg import block_diag

from ao import PeriodicGrid
from ao.two_center import bloch_block, nonlocal_matrices
from periodic.images import image_phases
from periodic.mesh import k_partners, same_q
from .phonons import project_vertices


def _adj(a):
    return a.conj().swapaxes(-1, -2)


def pulay_modes(ground, response):
    """Upgrade archived scalar g_Ry in the same equilibrium KS and phonon gauges.

    Only the two external legs are missing. Their ket contribution before
    selecting the displaced atom is C^H <AO|h|dAO> - E C^H <AO|dAO>.
    No induced field or Sternheimer solve is needed for this difference.
    """
    g = ground
    if g.nspin != 1 or getattr(g, "metallic", False):
        raise ValueError("Pulay mode recovery requires an insulating nspin=1 ground state")
    partner = k_partners(g.k, g.weights, response["q"])
    if not np.array_equal(partner, response["k_plus_q"]):
        raise ValueError("Inconsistent k+q partners for Pulay mode recovery")
    ints = g.ints
    ket = ints.dt + g.local_ket[0]
    for b, db, coupling in ints.projectors:
        # The AO derivative is the negative projector-centre derivative.
        ket -= (b @ coupling)[:, None] @ _adj(db)
    if g.alpha:
        ket += _adj(np.linalg.solve(ints.s, g.fock))[:, None] @ ints.ds
    left = _adj(g.c)[:, None]
    residual = left @ ket - g.e[:, None, :, None]*(left @ ints.ds)
    delta = np.empty((3*len(g.sites), *g.e.shape, g.e.shape[-1]), complex)
    for atom, sl in enumerate(ints.slices):
        leg = residual[:, :, :, sl]
        c = g.c[:, None, sl, :]
        delta[3*atom:3*atom+3] = (leg[partner] @ c + _adj(leg @ c[partner])).swapaxes(0, 1)
    modes = np.asarray(response["eigenvectors"])
    valid = np.asarray(response["valid_mode"], bool)
    omega = np.sqrt(np.maximum(response["omega2_au"], 0.))
    return response["g_Ry"]+project_vertices(g.masses, delta, omega, modes, valid)


def _integrals(sc, bra_sites, ket_sites, tables, atoms):
    """AO columns on selected ket centres, with independently movable bra and ket."""
    t = sc.g.tables
    offsets = np.cumsum([0]+[len(t.orbitals[it]) for it in sc.species])
    cols = np.concatenate([np.arange(offsets[j], offsets[j+1]) for j in atoms])
    out = np.empty((len(tables), len(sc.super_k), offsets[-1], len(cols)), complex)
    start = 0
    for j in atoms:
        jt = sc.species[j]
        stop = start+len(t.orbitals[jt])
        for i, it in enumerate(sc.species):
            reach = t.basis.rcut_max(it)+t.basis.rcut_max(jt)
            r, phase = image_phases(sc.lattice, ket_sites[j]-bra_sites[i], reach, sc.super_k)
            for data, table in zip(out, tables):
                block, _ = bloch_block(table, t.orbitals[it], t.orbitals[jt], r, phase, gradients=False)
                data[:, offsets[i]:offsets[i+1], start:stop] = block
        start = stop
    return cols, out


def cross_overlap(sc, sites, atoms):
    """Selected columns of S(u,0) in cell-major AO order."""
    cols, (cross,) = _integrals(sc, sites, sc.sites, [sc.g.tables.s], atoms)
    return cols, cross


def transport_hamiltonian(overlap, energies):
    """Polar alignment of a complete displaced eigensystem, M = <psi(u)|psi(0)>."""
    if overlap.shape[-2] != overlap.shape[-1] or overlap.shape[:-1] != energies.shape:
        raise ValueError("Transport requires all folded bands including the empty states")
    left, sigma, right = np.linalg.svd(overlap)
    if np.any(sigma < 1.e-7):
        raise ValueError("Singular cross-geometry overlap in Pulay transport; check basis and step")
    u = left @ right
    return _adj(u) @ (energies[..., :, None]*u)


class FoldedFrame:
    """All primitive k and band columns in each supercell Bloch block."""
    def __init__(self, sc, partner):
        self.sc, self.partner = sc, partner
        self.n = len(sc.cells)
        self.indices = np.stack([np.flatnonzero(sc.groups == i) for i in range(len(sc.super_k))])
        if self.indices.shape[1] != self.n:
            raise ValueError("Pulay transport needs a complete folded k mesh")
        self.slot = np.empty(len(sc.g.k), int)
        self.slot[self.indices] = np.arange(self.n)

    @cached_property
    def c(self):
        sc = self.sc
        n = self.n*sc.g.c.shape[-1]
        return np.stack([np.einsum("kr,kij->rikj", sc.bloch[k], sc.g.c[k]).reshape(n, n)
                         for k in self.indices])/np.sqrt(self.n)

    def blocks(self, matrix):
        """N times each (k+t,k) block, in the primitive ordering of the caller."""
        nb = self.sc.g.c.shape[-1]
        a = matrix.reshape(len(self.indices), self.n, nb, self.n, nb)
        return self.n*a[self.sc.groups, self.slot[self.partner], :, self.slot, :]

    def transported(self, state, sites, order):
        """Pull the displaced supercell KS Hamiltonian back to the common reference."""
        if not np.all(same_q(state["kpoints"], self.sc.super_k)):
            raise ValueError("Unexpected supercell k ordering for Pulay transport")
        _, cross = cross_overlap(self.sc, sites, range(len(sites)))
        overlap = _adj(state["coefficients"][:, order]) @ cross @ self.c
        return self.blocks(transport_hamiltonian(overlap, state["eigenvalues_Ry"]))


class GeometryCorrection(FoldedFrame):
    """Differentiate only endpoint motion, with the screened local field linearized.

    The fixed-endpoint Hessian already contains the complete SCF potential
    response. Here both endpoints see the same displaced KB projectors and
    local field. The projected Fock difference needs only its equilibrium
    value because L^(-1/2)-I starts at second order.
    """
    def __init__(self, sc, partner, phase):
        super().__init__(sc, partner)
        self.phase = phase
        self.fields = [None]*self.n
        g = sc.g
        self.mesh = sc.repeat*g.mesh
        self.offsets = np.cumsum([0]+[len(g.tables.orbitals[it]) for it in sc.species])

    def set_field(self, i, field):
        g = self.sc.g
        field = np.asarray(field)
        if field.shape != (len(g.sites), 3, np.prod(g.mesh)) or not np.isfinite(field).all():
            raise ValueError("Expected finite field_Ry_per_bohr[atom, axis, primitive grid point]")
        self.fields[i] = field

    def check_fields(self):
        if any(v is None for v in self.fields):
            raise ValueError("Pulay correction requires field_Ry_per_bohr at every q (dfpt.run --save-fields)")

    def _field(self, u):
        # v_q already includes the phase within a primitive cell. The remaining
        # phase is exp(+2 pi i q.(T-R)) for observation cell T and source R.
        g = self.sc.g
        v = np.zeros((self.n, np.prod(g.mesh)), complex)
        for r, atom, axis in np.argwhere(u != 0):
            fields = np.stack([f[atom, axis] for f in self.fields])
            v += u[r, atom, axis]/self.n * (self.phase.T @ (self.phase[:, r, None].conj()*fields))
        if np.max(abs(v.imag)) > 1.e-7*max(1., np.max(abs(v.real))):
            raise ValueError("Inconsistent q and -q fields for a real Pulay displacement")
        return (v.real+g.v).reshape(*self.sc.repeat, *g.mesh).transpose(0, 3, 1, 4, 2, 5).ravel()

    def _grid(self, sites):
        from pyabacus.ModuleGint import GridIntegrator
        sc = self.sc
        grid = GridIntegrator(sc.lattice, sites, sc.species, sc.g.basis, self.mesh)
        return PeriodicGrid(grid, self.mesh, sc.super_k, self.offsets)

    @cached_property
    def _reference(self):
        sc, t = self.sc, self.sc.g.tables
        _, (s, kinetic) = _integrals(sc, sc.sites, sc.sites, [t.s, t.t], range(len(sc.sites)))
        return s, kinetic, self._grid(sc.sites)

    @cached_property
    def _fock(self):
        g = self.sc.g
        f = _adj(g.c) @ g.fock @ g.c
        return np.stack([block_diag(*f[k]) for k in self.indices])

    def _matrix(self, u):
        sc, g = self.sc, self.sc.g
        sites = sc.sites+u.reshape(-1, 3)
        field = self._field(u)
        s0, kinetic, grid0 = self._reference
        moved = np.flatnonzero(np.any(u.reshape(-1, 3), axis=1))
        if len(moved):
            # Only rows and columns on moving atoms change in S and T.
            cols, changes = _integrals(sc, sites, sites, [g.tables.s, g.tables.t], moved)
            s, h = s0.copy(), kinetic.copy()
            for matrix, change in zip((s, h), changes):
                matrix[:, :, cols] = change
                matrix[:, cols, :] = _adj(change)
            cross = s.copy()
            cross[:, :, cols] = cross_overlap(sc, sites, moved)[1]
            grid = self._grid(sites)
        else:
            s = cross = s0
            h, grid = kinetic.copy(), grid0
        y = cross @ self.c
        a = np.linalg.solve(s, y)
        eig, vec = np.linalg.eigh(_adj(y) @ a)
        if np.any(eig < 1.e-14):
            raise ValueError("Singular projected metric in Pulay correction; check basis and step")
        scale = (vec/np.sqrt(eig[:, None, :])) @ _adj(vec)
        b = a @ scale
        h += grid.project(field)
        h += nonlocal_matrices(g.tables, sc.lattice, sites, sc.species, sc.super_k)
        fixed = kinetic+grid0.project(field)
        fixed += nonlocal_matrices(g.tables, sc.lattice, sc.sites, sc.species, sc.super_k,
                                   projector_sites=sites)
        correction = _adj(b) @ h @ b - _adj(self.c) @ fixed @ self.c
        if g.alpha:
            correction += scale @ self._fock @ scale - self._fock
        return self.blocks(correction)

    @cached_property
    def _zero(self):
        return self._matrix(np.zeros((self.n, *self.sc.g.sites.shape)))

    def change(self, u):
        return self._matrix(u)-self._zero
