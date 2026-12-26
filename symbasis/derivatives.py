"""Explicit force terms at fixed scalar SA density and fixed lattice.

Return local contributions. Sum over ranks, then project the atomic vectors
with the ground-state group once, together with the other force terms.
"""
from math import isqrt

import numpy as np

from .group import pair_orbits


def _bond_force(out, i, j, adjoint, gradients):
    """The tabulated displacement is centre j minus centre i."""
    for axis, block in gradients:
        value = np.vdot(adjoint, block).real
        out[i, axis] -= value
        out[j, axis] += value


def _strips(n, width):
    for start in range(0, n, width):
        yield slice(start, min(n, start+width))


class InvariantDerivatives:
    """Occupied factors of the converged density in the frozen orbital frame."""

    def __init__(self, mapping, p, frame):
        self.mapping = mapping
        self.rotations, self.signs = zip(*mapping.density_factors(p))
        self.coeff = [z @ u for z, u in zip(frame, self.rotations)]

    def grid_force(self, grid, integrator, potential):
        """Moving-AO contribution from the representative points of a scalar field."""
        sym = self.mapping.sym
        points = grid.orbits.points
        # The adjoint includes all images of each point, even those on other ranks.
        back = grid.orbits.adjoint(potential, grid.weights)[:, 0].real
        out = np.zeros((len(sym.ops[0].perm), 3))
        if not len(points):
            return out
        phases = {}
        for tile in integrator.tiles(512, gradients=True):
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
                    phases[r] = np.exp(2j*np.pi*(sym.k @ r))
                values = image.values[rows] if grid.mode == "table" else None
                _, copies = images.setdefault(image.atom, (image.orbitals, []))
                copies.append((phases[r], values, image.gradients[:, rows]))
            for k, c in enumerate(self.coeff):
                if grid.mode == "orbitals":
                    psi = grid.psi[k, lo:hi] @ self.rotations[k]
                else:
                    # Table mode has discarded the orbital samples.
                    psi = np.zeros((hi-lo, c.shape[1]), complex)
                    for orbitals, copies in images.values():
                        if len(copies) == 1:
                            phase, values, _ = copies[0]
                            psi += phase[k]*(values @ c[orbitals])
                        else:
                            chi = sum(p[k]*v for p, v, _ in copies)
                            psi += chi @ c[orbitals]
                weights = 2*grid.dv*sym.weights[k]*back[lo:hi]
                left = weights[:, None]*psi.conj()*self.signs[k]
                for atom, (orbitals, copies) in images.items():
                    # Different images have different gradients but the
                    # occupied-to-AO contraction is shared by the entire atom.
                    adjoint = left @ c[orbitals].T
                    for phase, _, grad in copies:
                        out[atom] += np.einsum("dps,ps->d", grad, (phase[k]*adjoint).real)
        return out

    def exchange_force(self, action, *, reduce_pairs=True, strip_bytes=32 << 20):
        """Differentiate the quadratic RI energy, without forming a derivative kernel."""
        products = action.products
        dc, dv = products.gradients
        out = np.zeros((len(products.ao), 3))
        if not dc and not dv:
            return out
        nk = len(self.coeff)
        if reduce_pairs:
            pairs = pair_orbits(self.mapping.operations)
        else:
            # Componentwise thresholds need not commute with Cartesian rotations.
            pairs = ((k, l, 1, k != l) for k in range(nk) for l in range(k, nk))
        # B, signed B and V B are each auxiliary by occupied-pair. Bound all three.
        width = max(1, isqrt(strip_bytes//(3*16*products.naux)))
        # Unlike the SCF action, the derivatives are sharded by first atom.
        # Every rank visits all representative pairs and contracts only its rows.
        cells = np.indices(products.mesh).reshape(3, -1)
        for k, l, count, reverse in pairs:
            metric = products.vq[products.transfer(k, l)] if dc else None
            phases = np.exp(2j*np.pi*(self.mapping.sym.k[[k, l]] @ cells)).reshape(2, *products.mesh)
            pair = np.zeros_like(out)
            for a in _strips(len(self.signs[k]), width):
                for b in _strips(len(self.signs[l]), width):
                    self._exchange_strip(products, k, l, a, b, metric, phases, pair)
            out += count*(2 if reverse else 1)*pair
        # action.scale includes the Fock sign, spin, Ry conversion and one 1/Nk.
        return (-action.scale/(2*nk))*out

    def _exchange_strip(self, products, k, l, a, b, metric, phases, out):
        rotations = self.rotations[k][:, a], self.rotations[l][:, b]
        left, right = self.coeff[k][:, a], self.coeff[l][:, b]
        vertex = products.vertex(k, l, slice(None), rotations=rotations)
        signs = self.signs[k][a, None]*self.signs[l][None, b]
        source = vertex*signs.ravel()
        dc, dv = products.gradients
        if dc:
            weighted = (metric @ source).reshape(products.naux, left.shape[1], right.shape[1])
        pk, pl = phases
        ao, aux = products.ao, products.aux
        # All periodic images of a given atom pair share the same adjoints
        # before applying the two centre phases and the Coulomb phase.
        for (i, j), images in dc.items():
            g = weighted[aux[i]]
            one = (left[ao[i]] @ g) @ right[ao[j]].conj().T
            two = ((left[ao[j]] @ g) @ right[ao[i]].conj().T).swapaxes(1, 2)
            for r, derivatives in images.items():
                adjoint = pl[r].conj()*one + pk[r]*two
                _bond_force(out, i, j, 2*adjoint.real, derivatives)
        for (i, j), images in dv.items():
            product = vertex[aux[i]].conj() @ source[aux[j]].T
            for r, derivatives in images.items():
                adjoint = (pl[r]*pk[r].conj())*product
                _bond_force(out, i, j, adjoint.real, derivatives)
