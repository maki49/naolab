"""Explicit scalar derivatives on representative grid points and RI bonds.

The DFT path returns a local contribution for the final group projection.
For displaced and excited states transport each contribution separately.
"""
import numpy as np

from ao.low_rank import Factors, exchange_force
from .force_orbits import bond_weights
from .group import pair_orbits


def _tiles(integrator, points, k, *, values=True):
    """Group translated copies by atom, retaining their physical cell labels."""
    if not len(points):
        return
    phases = {}
    real = np.array_equal(2*k, np.rint(2*k))
    # Amortize tile setup on small cells without widening large AO panels.
    width = min(2048, max(512, (1 << 16)//integrator.nao))
    for tile in integrator.tiles(width, gradients=True):
        if tile.points.start > points[-1]:
            break
        lo, hi = np.searchsorted(points, (tile.points.start, tile.points.stop))
        if lo == hi:
            continue
        rows = points[lo:hi]-tile.points.start
        images = {}
        for image in tile.images:
            if not image.support[rows].any():
                continue
            r = tuple(image.translation)
            if r not in phases:
                angle = 2*np.pi*(k @ r)
                phases[r] = np.cos(angle) if real else np.exp(1j*angle)
            phi = image.values[rows] if values else None
            _, copies = images.setdefault(image.atom, (image.orbitals, []))
            copies.append((phases[r], phi, image.gradients[:, rows], r))
        if images:
            yield slice(lo, hi), images


def _bloch(copies, k):
    if len(copies) == 1 and copies[0][0][k] == 1:
        return copies[0][1]
    return sum(phase[k]*v for phase, v, _, _ in copies)


def grid_forces(integrator, points, kpoints, weights, terms, nat, *, samples=None):
    """Local moving-AO forces. Fields have a column per return rotation.

    Use one column for an invariant DFT field with a final group projection.
    Multiple potentials can share the same density and its derivative.
    """
    grouped = {}
    real = np.array_equal(2*kpoints, np.rint(2*kpoints))
    out = np.zeros((len(terms), terms[0][0].shape[1], nat, 3))
    for i, (field, factors) in enumerate(terms):
        grouped.setdefault(id(factors), (factors, []))[1].append((out[i], field))
    for part, images in _tiles(integrator, points, kpoints, values=samples is None):
        for k, weight in enumerate(weights):
            if samples is None:
                phi = {i: _bloch(copies, k) for i, (_, copies) in images.items()}
            for factors, targets in grouped.values():
                factor = factors[k]
                c = factor.left
                if samples is None:
                    dtype = np.result_type(c, float) if real else complex
                    psi = np.zeros((part.stop-part.start, c.shape[1]), dtype)
                    for atom, (orbitals, _) in images.items():
                        psi += phi[atom] @ c[orbitals]
                else:
                    psi = samples(k, part)
                left = (2*integrator.grid_weight*weight)*psi.conj()*factor.sign
                for atom, (orbitals, copies) in images.items():
                    adjoint = left @ c[orbitals].T
                    grad = 0.
                    for phase, _, g, _ in copies:
                        a = adjoint.real if phase[k] == 1 else (phase[k]*adjoint).real
                        grad += np.einsum("dps,ps->pd", g, a)
                    for force, field in targets:
                        force[:, atom] += field[part].T @ grad
    return out


def _restore_motion(orbits, operations, q, values):
    """Restore all Cartesian displacement columns from representative grid rows.

    If g x = b + R, d rho(x) u = exp(iqR) d rho(b) D_disp(g,q) u.
    The cell shift of each source atom enters D_disp separately.
    """
    out = np.empty((*values.shape[:2], len(orbits.move)), complex)
    for j, op in enumerate(operations):
        rows = np.flatnonzero(orbits.move == j)
        if not len(rows):
            continue
        atom_phase = np.exp(-2j*np.pi*(op.shift @ q))
        for atom, target in enumerate(op.perm):
            v = op.q.T @ values[target][:, orbits.owner[rows]]
            out[atom][:, rows] = v*(atom_phase[atom]*orbits.phase[rows])
    return out


def basis_motion(orbits, operations, q, grid, kpoints, weights, density, potential):
    """Serial DFPT source. Evaluate both moving density and local ket on one grid.

    The density is Hermitian and time even. The scalar ground-state potential
    must be invariant to use the same representatives for the ket derivative.
    """
    if orbits.domain.size != 1:
        raise ValueError("DFPT basis motion requires the complete primitive grid")
    points = orbits.points
    nat = len(operations[0].perm)
    sampled = np.zeros((nat, 3, len(points)), complex)
    field = np.asarray(potential).ravel()
    symmetric = np.allclose(field, field[points[orbits.owner]], atol=1.e-10, rtol=1.e-10)
    if symmetric:
        back = np.bincount(orbits.owner, weights=field, minlength=len(points))*grid.grid_weight
        ket = np.zeros((len(kpoints), 3, grid.nao, grid.nao), complex)
    phonon = {}
    for part, images in _tiles(grid, points, kpoints):
        for k, weight in enumerate(weights):
            chi = np.zeros((part.stop-part.start, grid.nao), complex)
            for orbitals, copies in images.values():
                chi[:, orbitals] = _bloch(copies, k)
            adjoint = (chi @ density[k]).conj()
            if symmetric:
                bra = chi.conj().T*back[part]
            for atom, (orbitals, copies) in images.items():
                if symmetric:
                    derivative = sum(phase[k]*grad for phase, _, grad, _ in copies)
                    ket[k, :, :, orbitals] -= bra @ derivative
                for phase, _, grad, r in copies:
                    if r not in phonon:
                        phonon[r] = np.exp(2j*np.pi*(q @ r))
                    a = (phase[k]*adjoint[:, orbitals]).real
                    sampled[atom, :, part] -= 2*weight*phonon[r]*np.einsum("dps,ps->dp", grad, a)
    result = _restore_motion(orbits, operations, q, sampled)
    if not symmetric:
        return result, None
    # Rotate the polar derivative and both orbital legs. Kets carry no
    # displacement phase until the caller assembles the two (k+q,k) legs.
    full = np.zeros_like(ket)
    for op in operations:
        for block, target in zip(ket, op.targets):
            image = op.transform(block, kpoints[target], matrix=True)
            full[target] += np.einsum("ab,bij->aij", op.q, image)
    return result, full/len(operations)


class InvariantDerivatives:
    """Occupied factors of the converged density in the frozen orbital frame."""

    def __init__(self, mapping, p, frame):
        self.mapping = mapping
        self.rotations, self.signs = zip(*mapping.density_factors(p))
        self.coeff = [z @ u for z, u in zip(frame, self.rotations)]

    def grid_force(self, grid, integrator, potential):
        """Moving-AO contribution from the representative points of a scalar field."""
        sym = self.mapping.sym
        back = grid.orbits.adjoint(potential, grid.weights).real
        factors = [Factors(c, s) for c, s in zip(self.coeff, self.signs)]
        def samples(k, part):
            return grid.psi[k, part] @ self.rotations[k]
        return grid_forces(integrator, grid.orbits.points, sym.k, sym.weights, [(back, factors)],
                           len(sym.ops[0].perm), samples=samples if grid.mode == "orbitals" else None)[0, 0]

    def exchange_force(self, action, *, reduce_pairs=True, strip_bytes=32 << 20):
        """Differentiate the quadratic RI energy, without forming a derivative kernel."""
        # Cartesian screening can break covariance. Only use pair orbits
        # when the caller has certified the exact, unscreened tables.
        pairs = pair_orbits(self.mapping.operations) if reduce_pairs else None
        factors = [Factors(u, s) for u, s in zip(self.rotations, self.signs)]
        # action.scale includes -2 alpha / (spin degeneracy * Nk).
        weight = -action.scale*len(factors)/4
        # Fixing the full k mesh pointwise also fixes every selected pair.
        bonds = None
        if reduce_pairs:
            fixed = [op for op in self.mapping.operations if np.array_equal(op.targets, np.arange(len(factors)))]
            bonds = bond_weights(fixed)
        return weight*exchange_force(action.products, factors, pairs=pairs, bonds=bonds, strip_bytes=strip_bytes)


def symmetric_grid_forces(orbits, operations, grid, kpoints, weights, terms):
    """Global forces for real density lines, with arbitrary scalar potentials.

    For g x = b + R the derivative at x is the value at b transported by
    character(g) times the inverse polar/atom action. Keep the actual field
    at x even if numerical XC cutoffs break the symmetry of the potential.
    """
    from ao.low_rank import factor_density

    fields = np.column_stack([np.asarray(v, float).ravel()*sign[orbits.move] for v, _, sign in terms])
    pulled = orbits.by_move(fields)
    del fields
    factors, weighted = {}, []
    for i, (_, density, _) in enumerate(terms):
        if id(density) not in factors:
            factors[id(density)] = factor_density(density)
        weighted.append((pulled[:, :, i], factors[id(density)]))
    local = grid_forces(grid, orbits.points, kpoints, weights, weighted, len(operations[0].perm))
    total = sum(local[:, i, op.perm] @ op.q for i, op in enumerate(operations))
    return orbits.domain.sum(total)
