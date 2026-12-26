"""Explicit force terms at fixed scalar SA density and fixed lattice.

Return local contributions. Sum over ranks, then project the atomic vectors
with the ground-state group once, together with the other force terms.
"""
import numpy as np

from ao.low_rank import Factors, exchange_force
from .group import pair_orbits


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
        # Cartesian screening can break covariance. Only use pair orbits
        # when the caller has certified the exact, unscreened tables.
        pairs = pair_orbits(self.mapping.operations) if reduce_pairs else None
        factors = [Factors(u, s) for u, s in zip(self.rotations, self.signs)]
        # action.scale includes -2 alpha / (spin degeneracy * Nk).
        weight = -action.scale*len(factors)/4
        return weight*exchange_force(action.products, factors, pairs=pairs, strip_bytes=strip_bytes)
