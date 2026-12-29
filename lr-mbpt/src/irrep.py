"""One multiplicity space of the finite-Q TDA operator in the original KS gauge."""
from operator import index

import numpy as np

from linalg.parallel import root_call
from symbasis.exchange import project_exchange
from symbasis.factorized import factorized_exchange
from symbasis.grid import DensityMap
from symbasis.pairs import TransitionMap
from lr.solvers import casida_roots


class IrrepBlock(TransitionMap):
    """Apply W_alpha^H A W_alpha on one small irrep of the TDA operator."""

    def __init__(self, sector, label):
        self.sector = sector
        self.grid_map = self.exchange_matrix = self.ri_exchange = None
        self._reserved = 0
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
        self.gaps = self.reduced_diagonal(sector.gaps)

    @property
    def required_grid(self):
        s = self.sector
        if s.integrals.grid in ("ao", "auto"):
            return 0
        nk, no, nv = s.gaps.shape
        return s.integrals.required_grid(*s.grid_orbits.storage(nk, no+nv, self))

    @property
    def matrix_bytes(self):
        return 16*self.size**2

    @property
    def projection_bytes(self):
        return self.matrix_bytes + self.slab_bytes

    def _prepare_grid(self):
        s = self.sector
        if s.integrals.grid != "ao":
            no, nv = s.gaps.shape[1:]
            self.grid_map = DensityMap.prepare(
                s.grid_orbits, s.g.grid.integrator, s.g.k, s.g.c[:, :, s.occ.start:s.virt.stop],
                s.g.weights, s.partner, slice(0, no), slice(no, no+nv), self, s.integrals, self._reserved)
        self._prepared = True

    def _release_grid(self):
        self.grid_map = None
        self._prepared = False

    def apply(self, z):
        if not self._prepared:
            next(_prepared_blocks([self]))
        s = self.sector
        z = np.asarray(z).reshape(self.size)
        native_exchange = s.exchange is not None and self.exchange_matrix is None and self.ri_exchange is None
        n = next(iter(self.actions.values())).shape[0] if native_exchange and s.exx_symmetry else 1
        batch = self._columns(z, np.arange(n)).T.reshape(n, *s.gaps.shape)
        x = batch[0]
        # Sum partial AO results together. Cached actions are already collective.
        local = None if self.grid_map is not None else s._scalar_local(x)
        if native_exchange:
            ex = (s._reduced_exchange(batch, self.actions)[0] if s.exx_symmetry else
                  s._exchange_action(x))
            local = s.alpha*ex if local is None else local + s.alpha*ex
        y = s.gaps*x
        if local is not None:
            y += s.g.domain.sum(local)
        out = self.project(y)
        if self.grid_map is not None:
            rho = self.grid_map.density(z).reshape(s.fft.phase.shape)
            out += self.grid_map.project(s.potential(rho))
        if self.exchange_matrix is not None:
            out += self.exchange_matrix @ z
        elif self.ri_exchange is not None:
            out += self.ri_exchange.apply(self, z)
        return out


def _exchange_batches(blocks):
    """Keep one batch of exchange data live across all root expansions."""
    s = blocks[0].sector
    options = s.integrals
    products = None
    shared = 0
    if s.exchange is not None and (options.enabled or s.low_rank):
        # Unlike SCF, LR retains the half transforms across Q. Every requested
        # table must fit with them, including blocks using the AO exchange.
        largest_grid = max(b.required_grid for b in blocks)
        shared = s.exchange.trim_products(options.limit-largest_grid)
        if s.low_rank or options.factorized:
            nk, no, nv = s.gaps.shape
            products = s.exchange.pair_products(s.occ, s.virt, options.limit-largest_grid)
            if products is None:
                raise MemoryError("RI half transforms exceed symmetry_memory_mib")
            action = None
            if options.factorized:
                action = factorized_exchange(options, products, s.symmetry.operations, s.partner, slice(0, no),
                                             slice(no, no+nv), -2*s.alpha/nk, s.g.comm, largest_grid)
            for block in blocks:
                block.ri_exchange = action
                block._reserved = products.nbytes if action is None else action.nbytes
            yield blocks
            return
        if options.exchange != "ao":
            peak = [max(b.projection_bytes, b.matrix_bytes+b.required_grid) for b in blocks]
            required = max(largest_grid, max(peak) if options.exchange == "matrix" else min(peak))
            if options.fits(required):
                products = s.exchange.pair_products(s.occ, s.virt, options.limit-required)
                if products is None and options.exchange == "matrix":
                    raise MemoryError("RI half transforms exceed symmetry_memory_mib")
                if products is not None:
                    shared = products.nbytes

    if products is None:
        for block in blocks:
            block._reserved = shared
        yield blocks
        return

    def prepare(batch):
        nk, no, nv = s.gaps.shape
        matrices = project_exchange(products, s.symmetry.operations, s.partner, slice(0, no),
                                    slice(no, no+nv), batch, -2*s.alpha/nk, s.g.comm)
        reserved = products.nbytes + sum(a.nbytes for a in matrices)
        for b, matrix in zip(batch, matrices):
            b.exchange_matrix = matrix
            b._reserved = reserved
        return batch

    pending = []
    projection = matrices = grid = 0
    for block in blocks:
        if not options.fits(shared+max(block.projection_bytes, block.matrix_bytes+block.required_grid)):
            block._reserved = shared
            yield [block]
            continue
        # Projection slabs are gone when grid sampling starts. Matrices
        # coexist within a batch, whereas only one grid is live at a time.
        size, cost, required = block.matrix_bytes, block.projection_bytes, block.required_grid
        peak = max(projection+cost, matrices+size+max(grid, required))
        if pending and shared+peak > options.limit:
            yield prepare(pending)
            pending = []
            projection = matrices = grid = 0
        pending.append(block)
        projection += cost
        matrices += size
        grid = max(grid, required)
    if pending:
        yield prepare(pending)


def _prepared_blocks(blocks):
    for batch in _exchange_batches(blocks):
        for block in batch:
            block._prepare_grid()
            yield block


def _solve_batch(blocks, count, tol, solver, adaptive, initial_guess=None):
    """Merge sorted spectra lazily, counting each independent root d times."""
    limits = [min(b.size, (count+b.dimension-1)//b.dimension) for b in blocks]
    targets = limits.copy()
    if adaptive and solver == "iterative" and len(blocks) > 1:
        partners = sum(b.dimension for b in blocks)
        width = (count+partners-1)//partners
        # For a sizable fraction of the spectrum, take one pass. Reserve
        # space for the doubled LOBPCG trial block (at most n/5 columns).
        targets = [limit if b.size <= 10*limit else min(width, limit)
                   for b, limit in zip(blocks, limits)]

    results = [None]*len(blocks)
    active = None

    def solve(i, k):
        nonlocal active
        block = blocks[i]
        if isinstance(block, IrrepBlock) and block is not active:
            if active is not None:
                active._release_grid()
            block._prepare_grid()
            active = block
        previous = None if results[i] is None else results[i][1]
        guess = None
        if previous is None and initial_guess is not None:
            guess = np.column_stack([block.project(x, p) for p in range(block.dimension)
                                     for x in initial_guess.T])
        results[i] = casida_roots(block.apply, block.gaps, k, tol, comm=block.sector.g.comm,
                                  dtype=complex, solver=solver, previous=previous,
                                  trial_limit=2*limits[i], initial_guess=guess)

    for i, k in enumerate(targets):
        solve(i, k)

    while True:
        # Every unseen root lies above its block's last computed eigenvalue.
        # Grow the lowest such frontier first, updating the global upper bound
        # after each solve. Keep ambiguous frontiers within residual accuracy.
        pending = [(w[-1], i) for i, (w, _, _) in enumerate(results) if len(w) < limits[i]]
        if not pending:
            break
        edge, i = min(pending)
        known = np.concatenate([np.repeat(w, b.dimension) for b, (w, _, _) in zip(blocks, results)])
        if len(known) >= count:
            cutoff = np.partition(known, count-1)[count-1]
            if edge > cutoff + 2*tol:
                break
        solve(i, min(2*len(results[i][0]), limits[i]))

    candidates = []
    for block, (w, z, res) in zip(blocks, results):
        if isinstance(block, IrrepBlock):
            block._release_grid()
            block.exchange_matrix = block.ri_exchange = None
        candidates.extend((e, block, v, error) for e, v, error in zip(w, z.T, res))
    return candidates


def solve_irreps(sector, labels, nroots, tol, solver, *, adaptive=True, initial_guess=None):
    """Merge physical roots, retaining all partners of the last multiplet."""
    sym = sector.symmetry
    m = sym.multiplicities
    complete = labels is None and getattr(sym, "anti", None) is not None
    if initial_guess is not None and (initial_guess.ndim != 2 or initial_guess.shape[0] != sector.gaps.size
                                      or not initial_guess.shape[1] or not np.isfinite(initial_guess).all()):
        raise ValueError("Expected trial amplitudes in the full transition space")
    labels = list(np.flatnonzero(m)) if labels is None else list(map(index, labels))
    if not labels or len(set(labels)) != len(labels) or any(
            j < 0 or j >= len(m) or not m[j] for j in labels):
        raise ValueError("Choose distinct, nonempty irrep indices for this Q and band window")
    size = sum(m[j]*sym.irreps[j].shape[-1] for j in labels)
    count = min(size, 6) if nroots is None else index(nroots)
    if not 1 <= count <= size or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Invalid root count or tolerance for the selected irreps")

    candidates = []
    blocks = [sector.irrep(label) for label in labels]
    pairs = {}
    if complete:
        blocks, pairs = sym.representatives(blocks)
    # Each batch can independently supply at most the first count physical
    # states. Finish it before allocating the next batch of projected matrices.
    batches = _exchange_batches(blocks) if isinstance(blocks[0], IrrepBlock) else [blocks]
    for batch in batches:
        candidates.extend(_solve_batch(batch, count, tol, solver, adaptive, initial_guess))

    candidates.sort(key=lambda item: item[0])
    ends = np.cumsum([b.dimension*(2 if b.label in pairs else 1) for _, b, _, _ in candidates])
    stop = np.searchsorted(ends, count) + 1
    n = ends[stop-1]
    energies, residuals = np.empty(n), np.empty(n)
    x = np.empty((sector.gaps.size, n), complex, order="F")
    indices = np.empty(n, int)
    for end, (e, block, vector, error) in zip(ends, candidates[:stop]):
        sl = slice(end-block.dimension, end)
        energies[sl], residuals[sl], indices[sl] = e, error, block.label
        x[:, sl] = block.partners(vector)
        if block.label in pairs:
            other = slice(end-2*block.dimension, end-block.dimension)
            energies[other], residuals[other], indices[other] = e, error, pairs[block.label]
            x[:, other] = sym.anti_transform(x[:, sl])
    return energies, x, residuals, indices
