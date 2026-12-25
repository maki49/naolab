"""In-memory unitary little group of a scalar, finite-Q transition window."""
import numpy as np

from symbasis.group import little_group, scalar_operations
from symbasis.sewing import PairSymmetry, band_sewing


class TransitionSymmetry(PairSymmetry):
    """Transition window with optional exchange reduction for general probes."""
    def __init__(self, sector, *, atol=2e-6):
        g = sector.g
        if g.nspin != 1:
            raise ValueError("Finite-Q symmetry requires a scalar closed shell")
        ref, ops = little_group(scalar_operations(g), sector.q)
        occ, virt = band_sewing(ops, sector.partner, g.k, g.c, g.s, g.e,
                                sector.occ, sector.virt, atol=atol)
        super().__init__(ref, ops, sector.q, sector.partner, occ, virt)

    def exchange_actions(self, vectors):
        """Find all g for which (U_g X) B_g = X, without assigning irreps.

        The columns need not be orthonormal. A single generic probe often
        admits only the identity (plus the known primitive translations).
        """
        norms = np.linalg.norm(vectors, axis=0)
        actions = {}
        for index, op in enumerate(self.operations):
            if np.array_equal(op.w, np.eye(3)) and np.allclose(op.t, 0.):
                actions[index] = np.eye(len(norms))
                continue
            rotated = self.transform(index, vectors)
            mix = np.linalg.lstsq(rotated, vectors, rcond=1e-12)[0]
            error = np.linalg.norm(rotated @ mix - vectors, axis=0)
            if np.all(error <= 1e-10*norms) and np.linalg.norm(mix) < 1e5:
                actions[index] = mix
        return actions
