"""One multiplicity space of the finite-Q TDA operator in the original KS gauge."""
from operator import index

import numpy as np

from lr.parallel import root_call
from lr.solvers import casida_roots
from symbasis.exchange import project_exchange
from symbasis.pairs import TransitionMap


class IrrepBlock(TransitionMap):
    """Apply W_alpha^H A W_alpha on one small irrep of the TDA operator."""

    def __init__(self, sector, label):
        self.sector = sector
        self.exchange_matrix = None
        self._prepared = False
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

    @property
    def projection_bytes(self):
        nt = int(np.prod(self.sym.shape[1:]))
        copies = sum(len(star.members)*(sl.stop-sl.start) for star, sl, _ in self.parts)
        return 16*(self.size**2 + self.dimension*copies*nt)

    def apply(self, z):
        if not self._prepared:
            next(_prepared_blocks([self]))
        if self.exchange_matrix is not None:
            s = self.sector
            x = self.expand(z).reshape(s.gaps.shape)
            local = s.g.domain.sum(s._scalar_local(x))
            return self.project(s.gaps*x + local) + self.exchange_matrix @ z
        if self.sector.exx_symmetry and self.sector.exchange is not None:
            n = next(iter(self.actions.values())).shape[0]
            y = self.sector._apply_reduced(self._columns(z, np.arange(n)), self.actions)
            return self.project(y[:, 0])
        return self.project(self.sector.apply(self.expand(z)))


def _prepared_blocks(blocks):
    """Choose batches after counting the shared half transforms in the budget."""
    s = blocks[0].sector
    options = s.integrals
    products = None
    if s.exchange is not None and options.exchange != "ao":
        required = min(b.projection_bytes for b in blocks)
        if options.fits(required):
            products = s.exchange.pair_products(s.occ, s.virt, options.limit-required)
            if products is None and options.exchange == "matrix":
                raise MemoryError("RI half transforms exceed symmetry_memory_mib")

    def prepare(batch):
        nk, no, nv = s.gaps.shape
        matrices = project_exchange(products, s.symmetry.operations, s.partner, slice(0, no),
                                    slice(no, no+nv), batch, -2*s.alpha/nk, s.g.comm)
        for b, matrix in zip(batch, matrices):
            b.exchange_matrix = matrix
            b._prepared = True

    pending, used = [], 0
    for block in blocks:
        if products is None or not options.fits(products.nbytes+block.projection_bytes):
            block._prepared = True
            yield block
            continue
        cost = block.projection_bytes
        if pending and products.nbytes+used+cost > options.limit:
            prepare(pending)
            yield from pending
            pending, used = [], 0
        pending.append(block)
        used += cost
    if pending:
        prepare(pending)
        yield from pending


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
    blocks = [IrrepBlock(sector, label) for label in labels]
    for block in _prepared_blocks(blocks):
        d = block.dimension
        # Higher eigenvalues of this block already have at least count
        # physical roots below them, even before merging the other blocks.
        k = min(block.gaps.size, (count+d-1)//d)
        w, z, res = casida_roots(block.apply, block.gaps, k, tol, comm=sector.g.comm,
                                  dtype=complex, solver=solver)
        block.exchange_matrix = None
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
