"""In-memory unitary little group of a scalar, finite-Q transition window."""
from copy import copy
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class KStar:
    representative: int
    members: np.ndarray
    moves: np.ndarray           # one operation from the representative to each member
    stabilizer: np.ndarray
    multiplicities: np.ndarray  # independent local intertwiners per small irrep


class TransitionSymmetry:
    """Keep U_g as two small sewing matrices and a permutation of hole k."""

    def __init__(self, sector, *, atol=2e-6):
        from stateid.symmetry import project_sewing_matrix, spgrep_irreps
        from dft.src.symmetry import _compatible
        from dfpt.symmetry import orbital_map

        g = copy(sector.g)
        if g.nspin != 1:
            raise ValueError("Finite-Q symmetry requires a scalar closed shell")
        g.spinor = False
        # Intersect the crystal group with the weighted k mesh and FFT grid
        # before requesting small irreps. Keep the same Seitz representatives.
        ops = [op for op in _compatible(g, g.basis, 1, 1e-6) if not op.anti]
        self.reference = spgrep_irreps([op.w for op in ops], [op.t for op in ops],
                                       sector.q, bloch_phase=1)
        self.operations = tuple(ops[i] for i in self.reference.group.indices)
        self.irreps = self.reference.matrices
        self.q = sector.q
        self.shape = sector.gaps.shape
        self.holes, self.electrons = [], []
        for op in self.operations:
            dst = op.targets
            if not np.array_equal(dst[sector.partner], sector.partner[dst]):
                raise ValueError("Symmetry breaks the k to k+Q pairing")
            ao = orbital_map(op, g.k)

            def sew(bands):
                blocks = []
                for k, target in enumerate(dst):
                    result = project_sewing_matrix(
                        g.c[k, :, bands], g.c[target, :, bands], ao[k], g.s[k], g.s[target],
                        orthonormalize_basis=False, atol=atol)
                    b = result.matrix
                    delta = g.e[target, bands, None] - g.e[k, None, bands]
                    if (max(result.closure_error, result.ao_metric_error) > atol
                            or not np.allclose(b.conj().T @ b, np.eye(len(b)), atol=atol, rtol=0.)
                            or np.max(abs(b * delta)) > atol):
                        raise ValueError("KS band window is not closed under the little group; "
                                         "include complete multiplets or disable symmetry")
                    blocks.append(b)
                return np.array(blocks)

            self.holes.append(sew(sector.occ).conj())
            self.electrons.append(sew(sector.virt)[sector.partner])
        self.holes = np.asarray(self.holes)
        self.electrons = np.asarray(self.electrons)

    @cached_property
    def stars(self):
        """Count local intertwiners by characters before building any basis."""
        destinations = np.array([op.targets for op in self.operations])
        characters = np.array([np.trace(d, axis1=1, axis2=2) for d in self.irreps])
        visited = set()
        stars = []
        for r, images in enumerate(destinations.T):
            if r in visited:
                continue
            members, moves = np.unique(images, return_index=True)
            visited.update(members)
            h = np.flatnonzero(images == r)
            trace = (np.trace(self.holes[h, r], axis1=1, axis2=2)
                     * np.trace(self.electrons[h, r], axis1=1, axis2=2))
            counts = characters[:, h].conj() @ trace / len(h)
            m = np.rint(counts.real).astype(int)
            if np.any(m < 0) or not np.allclose(m, counts, atol=1e-5, rtol=0.):
                raise ValueError("Nonintegral multiplicity on the k stabilizer")
            stars.append(KStar(r, members, moves, h, m))
        return tuple(stars)

    @cached_property
    def multiplicities(self):
        m = np.sum([star.multiplicities for star in self.stars], axis=0)
        if m @ [d.shape[-1] for d in self.irreps] != np.prod(self.shape):
            raise ValueError("Incomplete little-group decomposition of the transition space")
        return m

    def transform(self, index, vectors):
        """U_g X in the original KS gauge. Columns are independent probes."""
        x = vectors.T.reshape(-1, *self.shape)
        out = np.empty(x.shape, complex)
        out[:, self.operations[index].targets] = (
            self.holes[index] @ x @ self.electrons[index].swapaxes(-1, -2))
        return out.reshape(len(x), -1).T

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
