"""Band sewing, stabilizers and multiplicities shared by TDA and static response."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .group import orbital_map, stars


@dataclass(frozen=True)
class KStar:
    representative: int
    members: np.ndarray
    moves: np.ndarray           # one operation from the representative to each member
    stabilizer: np.ndarray
    multiplicities: np.ndarray  # independent local intertwiners per small irrep


def band_sewing(operations, partner, kpoints, coeff, overlap, energies, occ, virt, *, atol=2.e-6):
    """Return B_o and B_v once, before conjugation or k+q indexing."""
    from stateid.symmetry import project_sewing_matrix

    occupied, empty = [], []
    for op in operations:
        dst = op.targets
        if not np.array_equal(dst[partner], partner[dst]):
            raise ValueError("Symmetry breaks the k to k+Q pairing")
        ao = orbital_map(op, kpoints)

        def sew(bands):
            blocks = []
            for k, target in enumerate(dst):
                source, metric = coeff[k, :, bands], overlap[k]
                if op.anti:
                    source, metric = source.conj(), metric.conj()
                result = project_sewing_matrix(
                    source, coeff[target, :, bands], ao[k], metric, overlap[target],
                    orthonormalize_basis=False, atol=atol)
                b = result.matrix
                delta = energies[target, bands, None] - energies[k, None, bands]
                if (max(result.closure_error, result.ao_metric_error) > atol
                        or not np.allclose(b.conj().T @ b, np.eye(len(b)), atol=atol, rtol=0.)
                        or np.max(abs(b * delta)) > atol):
                    raise ValueError("KS band window is not closed under the little group; "
                                     "include complete multiplets or disable symmetry")
                blocks.append(b)
            return np.array(blocks)

        occupied.append(sew(occ))
        empty.append(sew(virt))
    return np.array(occupied), np.array(empty)


class PairSymmetry:
    """Action on (k, initial band, final band) in the orthonormal KS frame."""
    def __init__(self, reference, operations, q, partner, initial, final):
        self.reference, self.operations = reference, operations
        self.irreps, self.q = reference.matrices, q
        self.shape = (len(partner), initial.shape[-1], final.shape[-1])
        self.holes = initial.conj()
        self.electrons = final[:, partner]

    @cached_property
    def stars(self):
        """Count local intertwiners by characters before building any basis."""
        characters = np.array([np.trace(d, axis1=1, axis2=2) for d in self.irreps])
        result = []
        for r, members, moves, h in stars(self.operations):
            trace = (np.trace(self.holes[h, r], axis1=1, axis2=2)
                     * np.trace(self.electrons[h, r], axis1=1, axis2=2))
            counts = characters[:, h].conj() @ trace / len(h)
            m = np.rint(counts.real).astype(int)
            if np.any(m < 0) or not np.allclose(m, counts, atol=1e-5, rtol=0.):
                raise ValueError("Nonintegral multiplicity on the k stabilizer")
            result.append(KStar(r, members, moves, h, m))
        return tuple(result)

    @cached_property
    def multiplicities(self):
        m = np.sum([star.multiplicities for star in self.stars], axis=0)
        if m @ [d.shape[-1] for d in self.irreps] != np.prod(self.shape):
            raise ValueError("Incomplete little-group decomposition of the transition space")
        return m

    def transform(self, index, vectors):
        """U_g X in the original KS gauge. Columns are independent probes."""
        x = vectors.T.reshape(-1, *self.shape)
        if self.operations[index].anti:
            x = x.conj()
        out = np.empty(x.shape, complex)
        out[:, self.operations[index].targets] = (
            self.holes[index] @ x @ self.electrons[index].swapaxes(-1, -2))
        return out.reshape(len(x), -1).T
