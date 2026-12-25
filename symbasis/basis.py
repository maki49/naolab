"""Independent intertwiners of a unitary little group in C order."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def intertwiners(factors, irrep):
    """Columns vec_C(F), F^H F normalized in trace to dim(irrep).

    Each factor is (nops, n, n). Factor tuples encode tensor products,
    e.g. (U_ao,) for orbitals or (B_occ.conj(), B_empty) for transitions.
    All arrays must use the same Seitz representatives and factor system.
    """
    d = irrep.shape[-1]
    n = int(np.prod([a.shape[-1] for a in factors]))
    if any(len(a) != len(irrep) for a in factors):
        raise ValueError("Mismatched stabilizer and irrep operations")
    if len(irrep) == 1:
        return sparse.eye(n*d, format="csr") * np.sqrt(d)

    def clean(b):
        # Tiny KS sewing noise would connect unrelated band multiplets.
        return sparse.csr_matrix(np.where(abs(b) > 1e-9, b, 0.))

    def product(j):
        a = clean(factors[0][j])
        for factor in factors[1:]:
            a = sparse.kron(a, clean(factor[j]), format="csr")
        return sparse.kron(a, clean(irrep[j].conj()), format="csr")

    projector = sum(product(j) for j in range(len(irrep))) / len(irrep)
    projector = (projector + projector.getH()) * .5
    projector.data[abs(projector.data) < 1e-12] = 0.
    projector.eliminate_zeros()
    # Diagonalize disconnected pieces separately. This also keeps F sparse
    # when only small degenerate KS multiplets mix at a representative.
    _, labels = connected_components(abs(projector), directed=False)
    order = np.argsort(labels, kind="stable")
    pieces = []
    for rows in np.split(order, np.cumsum(np.bincount(labels))[:-1]):
        w, u = np.linalg.eigh(projector[rows][:, rows].toarray())
        keep = w > .5
        if np.max(abs(w - keep)) > 1e-5:
            raise ValueError("Inconsistent sewing matrices on the k stabilizer")
        pieces.append(u[:, keep])
    basis = sparse.block_diag(pieces, format="csr")[np.argsort(order)]
    basis.eliminate_zeros()
    return basis * np.sqrt(d)
