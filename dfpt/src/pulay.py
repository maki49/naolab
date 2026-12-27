"""Pulay vertices in an equilibrium KS frame, for real scalar supercell displacements."""
from functools import cached_property

import numpy as np

from ao import BlochIntegrals, PeriodicGrid
from ao.two_center import bloch_block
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


class LocalFields(FoldedFrame):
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
        self._responses = {}
        g = sc.g
        self.mesh = sc.repeat*g.mesh
        self.offsets = np.cumsum([0]+[len(g.tables.orbitals[it]) for it in sc.species])

    def set_field(self, i, field):
        g = self.sc.g
        field = np.asarray(field)
        if field.shape != (len(g.sites), 3, np.prod(g.mesh)) or not np.isfinite(field).all():
            raise ValueError("Expected finite field_Ry_per_bohr[atom, axis, primitive grid point]")
        self.fields[i] = field
        self._responses.clear()

    def check_fields(self):
        if any(v is None for v in self.fields):
            raise ValueError("Pulay correction requires field_Ry_per_bohr at every q (dfpt.run --save-fields)")

    def _interleave(self, values):
        return values.reshape(*self.sc.repeat, *self.sc.g.mesh).transpose(0, 3, 1, 4, 2, 5).ravel()

    def _direction(self, atom, axis):
        # v_q already includes the phase within a primitive cell. The remaining
        # phase is exp(+2 pi i q.(T-R)) for observation cell T and source R.
        r, atom = divmod(atom, len(self.sc.g.sites))
        fields = np.stack([f[atom, axis] for f in self.fields])
        v = self.phase.T @ (self.phase[:, r, None].conj()*fields)/self.n
        if np.max(abs(v.imag)) > 1.e-7*max(1., np.max(abs(v.real))):
            raise ValueError("Inconsistent q and -q fields for a real Pulay displacement")
        return self._interleave(v.real)

    def _grid(self, sites):
        from pyabacus.ModuleGint import GridIntegrator
        sc = self.sc
        grid = GridIntegrator(sc.lattice, sites, sc.species, sc.g.basis, self.mesh)
        return PeriodicGrid(grid, self.mesh, sc.super_k, self.offsets)


# Symmetric ket Hessian components. The two bra/ket axes stay ordered.
_COMPONENT = ((0, 1, 2), (1, 3, 4), (2, 4, 5))


class _Equilibrium:
    """All unmasked AO derivatives, evaluated once per supercell at u=0."""
    def __init__(self, sc, c, grid):
        g = sc.g
        self.ints = ints = BlochIntegrals(g.tables, sc.lattice, sc.sites, sc.species, sc.super_k,
                                          hessians=True)
        self.grid = grid
        v = np.tile(g.v.reshape(g.mesh), sc.repeat).ravel()
        h = ints.t + grid.project(v)
        self.j = ints.dt + grid.ket_derivative(v, hermite=True)
        self.r2, self.mixed = grid.second_derivatives(v)
        self.r2 += ints.ddt
        for (b, db, d), ddb in zip(ints.projectors, ints.ddb):
            bd = b @ d
            h += bd @ _adj(b)
            # d/d(AO) = -d/d(beta) for <AO|beta>. The Hessian has positive sign.
            self.j -= bd[:, None] @ _adj(db)
            self.r2 += bd[:, None] @ _adj(ddb)
        # C C^H = S^-1 in the complete folded space. T_a contains only
        # displaced columns. X_a = Phi_a - Phi T_a is orthogonal to Phi.
        inverse = c @ _adj(c)
        dual = h @ inverse
        self.t = inverse[:, None] @ ints.ds
        self.r = self.j - dual[:, None] @ ints.ds  # <Phi|h|X_a>
        self.r2 -= dual[:, None] @ ints.dds        # <Phi|h (1-Pi)|Phi_ab>
        # Orthogonalization contributes -{Lambda,h}/2. The fixed projection
        # of Fock exchange instead needs +{Lambda,F}/2.
        self.normalization = -dual
        if g.alpha:
            for i in range(len(sc.super_k)):
                k = np.flatnonzero(sc.groups == i)
                f = np.einsum("kr,kij,ks->risj", sc.bloch[k], g.fock[k], sc.bloch[k].conj(),
                              optimize=True)
                self.normalization[i] += f.reshape(dual[i].shape) @ inverse[i]/len(k)

    def field(self, v, atom, axis):
        """Fixed AO matrix of h_a and its local ket derivative."""
        b, db, d = self.ints.projectors[atom]
        left = db[:, axis] @ d @ _adj(b)
        return self.grid.project(v) + left + _adj(left), self.grid.ket_derivative(v, hermite=True)


class AnalyticCorrection(LocalFields):
    """Endpoint correction in the reference polar gauge, without a geometry step.

    For coordinate a only the columns on its centre are needed. Work in
    those AO columns until the last two multiplications by C and C^H.
    """
    @cached_property
    def reference(self):
        return _Equilibrium(self.sc, self.c, self._grid(self.sc.sites))

    def _screened(self, atom, axis):
        key = atom, axis
        if key not in self._responses:
            # Keep at most two local field projections, independent of 3*Natom.
            if len(self._responses) == 2:
                self._responses.pop(next(iter(self._responses)))
            self._responses[key] = self.reference.field(self._direction(*key), *key)
        return self._responses[key]

    def _leg(self, a, i, b, j, ij):
        """Columns on b of <Phi|h_a|X_b> - <Phi|h|X_a> T_b."""
        eq = self.reference
        sa, sb = eq.ints.slices[a], eq.ints.slices[b]
        h_a, local = self._screened(a, i)
        t_b = eq.t[:, j, :, sb]
        value = local[:, j, :, sb] - h_a @ t_b
        beta, db, d = eq.ints.projectors[a]
        # One derivative moves the KB centre and the other moves a ket AO.
        value -= db[:, i] @ d @ _adj(db[:, j, sb])
        value -= beta @ d @ _adj(eq.ints.ddb[a][:, ij, sb])
        value -= eq.r[:, i, :, sa] @ t_b[:, sa]
        return value

    def derivative(self, cell, i, j):
        """N times the mixed endpoint derivative and optional linear correction."""
        eq, c = self.reference, self.c
        a, x = divmod(i, 3)
        b, y = divmod(j, 3)
        a += cell*len(self.sc.g.sites)
        xy = _COMPONENT[x][y]
        sa, sb = eq.ints.slices[a], eq.ints.slices[b]
        ta, tb = eq.t[:, x, :, sa], eq.t[:, y, :, sb]
        # Overlap and h between the two external legs X_a and X_b.
        gram = -eq.ints.dds[:, xy, sa, sb] - _adj(eq.ints.ds[:, x, :, sa]) @ tb
        cross = eq.mixed[:, x, y, sa, sb] - eq.ints.ddt[:, xy, sa, sb]
        for _, db, d in eq.ints.projectors:
            cross += db[:, x, sa] @ d @ _adj(db[:, y, sb])
        cross -= _adj(eq.j[:, x, :, sa]) @ tb + _adj(ta) @ eq.r[:, y, :, sb]

        col_b = self._leg(a, x, b, y, xy)
        col_a = self._leg(b, y, a, x, xy)
        col_b[:, sa] += cross
        if a == b:
            col_b += eq.r2[:, xy, :, sb]
        col_b += .5*eq.normalization[:, :, sa] @ gram
        col_a += .5*eq.normalization[:, :, sb] @ _adj(gram)
        matrix = _adj(c) @ col_b @ c[:, sb] + _adj(c) @ col_a @ c[:, sa]
        first = None
        if a == b and x == y:
            leg = _adj(c) @ eq.r[:, x, :, sa] @ c[:, sa]
            first = self.blocks(leg+_adj(leg))
        return self.blocks(matrix+_adj(matrix)), first
