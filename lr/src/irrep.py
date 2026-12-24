"""One multiplicity space of the finite-Q TDA operator in the original KS gauge."""
from operator import index

import numpy as np

from lr.parallel import root_call
from lr.solvers import casida_roots
from symbasis.pairs import TransitionMap


class IrrepBlock(TransitionMap):
    """Apply W_alpha^H A W_alpha on one small irrep of the TDA operator."""

    def __init__(self, sector, label):
        self.sector = sector
        super().__init__(sector.symmetry, label, collect=lambda f: root_call(sector.g.comm, f))
        d = self.dimension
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
        self.gaps = np.empty(self.size)
        for star, sl, basis in self.parts:
            delta = np.repeat(sector.gaps[star.representative].ravel(), d)
            self.gaps[sl] = (abs(basis).power(2).T @ delta) * (len(star.members)/d)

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
