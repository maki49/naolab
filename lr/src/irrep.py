"""One multiplicity space of the finite-Q TDA operator, in the original KS gauge."""
from operator import index

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from lr.parallel import root_call
from lr.solvers import casida_roots


def _local_basis(sym, star, irrep):
    """Columns vec_C(F_mu)/sqrt(n_star), ordered (occupied, empty, partner)."""
    r, h = star.representative, star.stabilizer
    d = irrep.shape[-1]
    if len(h) == 1:
        return sparse.eye(np.prod(sym.shape[1:])*d, format="csr") * np.sqrt(d/len(star.members))

    def clean(b):
        # Roundoff in the KS gauge can spuriously connect unrelated band pairs.
        return sparse.csr_matrix(np.where(abs(b) > 1e-9, b, 0.))

    # Orthogonal projector on U_h F = F D_h. Its left singular space at
    # singular value one is the +1 eigenspace of the Hermitian projector.
    projector = sum(sparse.kron(sparse.kron(clean(sym.holes[j, r]), clean(sym.electrons[j, r]),
                                             format="csr"), clean(irrep[j].conj()), format="csr")
                    for j in h) / len(h)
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
    return basis * np.sqrt(d/len(star.members))


class IrrepBlock:
    """Apply W_alpha^H A W_alpha without building W or the full TDA matrix."""

    def __init__(self, sector, label):
        self.sector = sector
        self.sym = sym = sector.symmetry
        self.label = label = index(label)
        if not 0 <= label < len(sym.irreps) or not sym.multiplicities[label]:
            raise ValueError("Expected a nonempty irrep index for this Q and band window")
        self.irrep = sym.irreps[label]
        self.dimension = d = self.irrep.shape[-1]
        # U_g X = X D_g. Only K(X_0) is needed, so restore it from the
        # representative blocks of all partners using D_g^H e_0.
        self.actions = {j: matrix[0].conj()[:, None] for j, matrix in enumerate(self.irrep)}
        if d > 1 and sector.exx_symmetry != "partners":
            line = {j: a[:1] for j, a in self.actions.items() if np.linalg.norm(a[1:]) < 1e-12}
            # If the line stabilizer has index d, a G orbit splits into
            # at most d line-stabilizer orbits. One input is then no more
            # expensive in output blocks than d inputs on the full group.
            if d*len(line) == len(self.actions):
                self.actions = line
        self.gaps = np.empty(sym.multiplicities[label])
        self.parts = []
        start = 0
        for star in sym.stars:
            m = star.multiplicities[label]
            if not m:
                continue
            # All ranks must use the same basis within a degenerate eigenspace.
            basis = root_call(sector.g.comm, lambda: _local_basis(sym, star, self.irrep))
            if basis.shape[1] != m:
                raise ValueError("Stabilizer projector rank disagrees with its character")
            sl = slice(start, start+m)
            self.parts.append((star, sl, basis))
            delta = np.repeat(sector.gaps[star.representative].ravel(), d)
            self.gaps[sl] = (abs(basis).power(2).T @ delta) * (len(star.members)/d)
            start += m

    def _columns(self, z, columns):
        z = np.asarray(z).reshape(self.gaps.size)
        nk, no, nv = self.sym.shape
        out = np.zeros((nk, len(columns), no, nv), complex)
        for star, sl, basis in self.parts:
            r, g = star.representative, star.moves
            loc = (basis @ z[sl]).reshape(no*nv, self.dimension)
            # X_k = U_g(r) X_r D_g^H. Apply the two factors of U separately.
            pairs = self.irrep[g][:, columns].conj() @ loc.T
            out[star.members] = (self.sym.holes[g, r, None]
                                 @ pairs.reshape(len(g), len(columns), no, nv)
                                 @ self.sym.electrons[g, r, None].swapaxes(-1, -2))
        return out.swapaxes(0, 1).reshape(len(columns), -1).T

    def partners(self, z):
        """All orthogonal partners as columns, with a common coefficient vector."""
        return self._columns(z, np.arange(self.dimension))

    def expand(self, z, partner=0):
        return self._columns(z, [partner])[:, 0]

    def project(self, vector, partner=0):
        """Adjoint of expand, summing the entire star for each representative."""
        y = np.asarray(vector).reshape(self.sym.shape)
        z = np.empty(self.gaps.size, complex)
        for star, sl, basis in self.parts:
            r, g = star.representative, star.moves
            back = (self.sym.holes[g, r].conj().swapaxes(-1, -2)
                    @ y[star.members] @ self.sym.electrons[g, r].conj())
            loc = back.reshape(len(g), -1).T @ self.irrep[g, partner]
            z[sl] = (basis.T @ loc.ravel().conj()).conj()
        return z

    def apply(self, z):
        if self.sector.exx_symmetry and self.sector.exchange is not None:
            n = next(iter(self.actions.values())).shape[0]
            y = self.sector._apply_reduced(self._columns(z, np.arange(n)), self.actions)
            return self.project(y[:, 0])
        return self.project(self.sector.apply(self.expand(z)))


def solve_irreps(sector, labels, nroots, tol, solver):
    """Merge physical roots, retaining all partners of the last multiplet."""
    sym = sector.symmetry
    m = sym.multiplicities
    labels = list(np.flatnonzero(m)) if labels is None else list(map(index, labels))
    if not labels or len(set(labels)) != len(labels) or any(
            j < 0 or j >= len(m) or not m[j] for j in labels):
        raise ValueError("Choose distinct, nonempty irrep indices for this Q and band window")
    size = sum(m[j]*sym.irreps[j].shape[-1] for j in labels)
    count = min(size, 6) if nroots is None else index(nroots)
    if not 1 <= count <= size or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Invalid root count or tolerance for the selected irreps")

    candidates = []
    for label in labels:
        block = IrrepBlock(sector, label)
        d = block.dimension
        # Higher eigenvalues of this block already have at least count
        # physical roots below them, even before merging the other blocks.
        k = min(block.gaps.size, (count+d-1)//d)
        w, z, res = casida_roots(block.apply, block.gaps, k, tol, comm=sector.g.comm,
                                  dtype=complex, solver=solver)
        candidates.extend((e, block, v, error) for e, v, error in zip(w, z.T, res))

    candidates.sort(key=lambda item: item[0])
    ends = np.cumsum([b.dimension for _, b, _, _ in candidates])
    stop = np.searchsorted(ends, count) + 1
    n = ends[stop-1]
    energies, residuals = np.empty(n), np.empty(n)
    x = np.empty((sector.gaps.size, n), complex, order="F")
    indices = np.empty(n, int)
    for end, (e, block, vector, error) in zip(ends, candidates[:stop]):
        sl = slice(end-block.dimension, end)
        energies[sl], residuals[sl], indices[sl] = e, error, block.label
        x[:, sl] = block.partners(vector)
    return energies, x, residuals, indices
