"""Unitary little-group reduction of static screening at fixed q."""
import numpy as np
from scipy.sparse.linalg import LinearOperator

from ao.periodic_grid import sample_orbitals
from ao.products import PairProducts
from linalg import solve_linear
from symbasis.basis import intertwiners
from symbasis.exchange import project_exchange
from symbasis.factorized import factorized_exchange
from symbasis.grid import DensityMap, GridOrbits
from symbasis.group import little_group
from symbasis.pairs import TransitionMap
from symbasis.sewing import PairSymmetry, band_sewing
from .symmetry import displacement


class ResponseSpace:
    """Orthonormal weighted KS pairs with rows (k, initial, final).

    The correction dP - rhs has only ov and vo components. The known
    occupied-occupied metric contribution stays in the original AO rhs.
    """
    def __init__(self, wave):
        g = wave.g
        self.partner = wave.partner
        self.c, self.dual = g.c, g.ints.s @ g.c
        self.sqrtw = np.sqrt(g.weights)[:, None, None]
        ref, ops = little_group(wave.little_group, wave.q)
        self.operations = ops
        self.irreps = ref.matrices
        self.displacements = np.array([displacement(op, wave.q) for op in ops])
        o, v = slice(0, g.no), slice(g.no, g.c.shape[-1])
        occ, virt = band_sewing(ops, wave.partner, g.k, g.c, g.ints.s, g.e, o, v)
        self.branches = [(o, v, PairSymmetry(ref, ops, wave.q, wave.partner, occ, virt)),
                         (v, o, PairSymmetry(ref, ops, wave.q, wave.partner, virt, occ))]
        # The static susceptibility acts after summing the two induced fields.
        # Retain both directions of the spin-summed density matrix.
        d = g.channels[0].degeneracy
        self.chi = (d/(g.e[:, o, None]-g.e[self.partner, None, v]),
                    d/(g.e[self.partner, None, o]-g.e[:, v, None]))

    def pack(self, dp):
        """Unweighted AO dP -> sqrt(w_k) (C_K^H S_K dP S_k C_k)^T."""
        return self.sqrtw*(self.dual[self.partner].conj().swapaxes(1, 2) @ dp
                           @ self.dual).swapaxes(1, 2)

    def unpack(self, pairs):
        return (self.c[self.partner] @ pairs.swapaxes(1, 2)
                @ self.c.conj().swapaxes(1, 2))/self.sqrtw

    def potential(self, field):
        """AO potential -> weighted KS pairs, without the density's overlap factors."""
        return self.sqrtw*(self.c[self.partner].conj().swapaxes(1, 2) @ field
                           @ self.c).swapaxes(1, 2)

    def blocks(self, directions):
        for label, irrep in enumerate(self.irreps):
            # A Cartesian source can excite multiple irreps. In one irrep
            # all partners share a reduced operator. Find independent source
            # combinations on the requested rows of the displacement basis.
            basis = intertwiners((self.displacements,), irrep)
            if not basis.shape[1]:
                continue
            d = irrep.shape[-1]
            rows = (np.asarray(directions)[:, None]*d+np.arange(d)).ravel()
            u, values, _ = np.linalg.svd(basis[rows].toarray(), full_matrices=False)
            mix = u[:, values > 1.e-10]
            if mix.shape[1] and any(sym.multiplicities[label] for _, _, sym in self.branches):
                yield ResponseBlock(self, label, mix)


class ResponseBlock:
    """Both orientations of one irrep, coupled by the induced potential."""
    def __init__(self, space, label, mix):
        self.space, self.label, self.mix = space, label, mix
        self.irrep = space.irreps[label]
        self.dimension = self.irrep.shape[-1]
        self.size = 0
        self.windows = []
        self.grid_map = self.exchange_matrix = self.ri_exchange = None
        chi = []
        for (initial, final, sym), response in zip(space.branches, space.chi):
            if sym.multiplicities[label]:
                mapping = TransitionMap(sym, label, collect=lambda f: f())
                sl = slice(self.size, self.size+mapping.size)
                self.windows.append((initial, final, sl, mapping))
                chi.append(mapping.reduced_diagonal(response))
                self.size = sl.stop
        self.chi = np.concatenate(chi)

    def project(self, pairs, partner=0):
        out = np.empty(self.size, complex)
        for initial, final, sl, mapping in self.windows:
            out[sl] = mapping.project(pairs[:, initial, final], partner)
        return out

    def expand(self, z, partner=0):
        pairs = np.zeros_like(self.space.c, dtype=complex)
        for initial, final, sl, mapping in self.windows:
            pairs[:, initial, final] = mapping.expand(z[sl], partner).reshape(mapping.sym.shape)
        return pairs

    def apply(self, wave, z):
        """J^H (1 - chi_0 K) J on one partner, with independent grid and RI choices."""
        space = self.space
        if self.grid_map is None and self.exchange_matrix is None and self.ri_exchange is None:
            dp = space.unpack(self.expand(z))
            return z - self.project(space.pack(wave.induced_response(dp)))

        native_exchange = wave.g.alpha and self.exchange_matrix is None and self.ri_exchange is None
        if self.grid_map is None or native_exchange:
            dp = space.unpack(self.expand(z))
        if self.grid_map is None:
            dn = wave.normalize_response(wave.density(dp))
            field = wave.response_potential(dn, 0., 0.)[1]
            y = self.project(space.potential(field))
        else:
            dn = wave.normalize_response(self.grid_map.density(z))
            y = self.grid_map.project(wave.response_field(dn[None])[0])
        if native_exchange:
            y += self.project(space.potential(wave.exchange.induced(dp)))
        elif self.exchange_matrix is not None:
            y += self.exchange_matrix @ z
        elif self.ri_exchange is not None:
            y += self.ri_exchange.apply(self, z)
        return z - self.chi*y

    def solve(self, wave, sources, out, tol):
        # For displacement embeddings L the projected right sides are
        # B[:,s,a] = sum_t b_t L[s,a,t]^*. Thus B = (B U) U^H for the
        # orthonormal basis U of the selected rows' column space.
        rhs = np.column_stack([self.project(p, a) for p in sources
                               for a in range(self.dimension)])
        last = value = None

        def action(z):
            # GMRES and the final true-residual check can request the same iterate.
            nonlocal last, value
            if last is None or not np.array_equal(z, last):
                last, value = z.copy(), self.apply(wave, z)
            return value.copy()

        op = LinearOperator((self.size, self.size), matvec=action, dtype=complex)
        iterations = []
        sol = np.empty((self.size, self.mix.shape[1]), complex)
        for j, b in enumerate((rhs @ self.mix).T):
            sol[:, j] = solve_linear(op, b, method="gmres", tol=tol, atol=tol*1.e-3,
                                     callback=iterations.append)
        cols = (sol @ self.mix.conj().T).reshape(self.size, len(out), self.dimension)
        for i, x in enumerate(out):
            for a in range(self.dimension):
                x += self.expand(cols[:, i, a], a)
        return len(iterations)


def _products(wave, peak, grid):
    g, options = wave.g, wave.integrals
    if not g.alpha or options.exchange == "ao":
        return None
    # One set of half transforms serves every irrep. Even an optional
    # exchange cache must leave room for every explicitly requested grid.
    required = grid
    if not options.factorized:
        required = max(required, max(peak) if options.exchange == "matrix" else min(peak))
    if not options.fits(required):
        return None
    exchange = wave.exchange
    labels = exchange.exx.auxiliary
    products = PairProducts.from_blocks(
        g.period, g.k, np.diff(g.ints.offsets), g.c,
        exchange.primitive_blocks(exchange.exx.c), exchange.primitive_blocks(exchange.exx.v),
        options.limit-required, auxiliary=None if labels is None else labels[:len(g.sites)])
    if products is None and options.require_exchange:
        raise MemoryError("RI half transforms exceed symmetry_memory_mib")
    return products


def prepared_blocks(wave, blocks):
    """Share orbital samples and RI half transforms, project one irrep at a time."""
    g, options = wave.g, wave.integrals
    if not options.enabled:
        yield from blocks
        return
    blocks = list(blocks)
    if not blocks:
        return
    orbits = psi = None
    if options.grid != "ao":
        from lr.domain import GridDomain
        orbits = GridOrbits(GridDomain(g.mesh), wave.response_space.operations, wave.q)
    storage = [(0, 0) if orbits is None else orbits.storage(len(g.k), g.c.shape[-1], b)
               for b in blocks]
    grid = [options.required_grid(*s) for s in storage]
    peak = [16*b.size**2 + max(required, sum(m.slab_bytes for _, _, _, m in b.windows))
            for b, required in zip(blocks, grid)]
    products = _products(wave, peak, max(grid))
    shared = products.nbytes if products is not None else 0
    full = slice(None)
    scale = -2*g.alpha/(g.channels[0].degeneracy*len(g.k))
    action = None
    if options.factorized:
        action = factorized_exchange(options, products, wave.response_space.operations, wave.partner,
                                     slice(0, g.no), slice(g.no, g.c.shape[-1]), scale, None, max(grid),
                                     coupled=True)
        shared = action.nbytes
    for block, cost, (samples, table) in zip(blocks, peak, storage):
        reserved = shared
        if action is not None:
            block.ri_exchange = action
        elif products is not None and shared+cost <= options.limit:
            if shared+cost+samples > options.limit:
                psi = None
            block.exchange_matrix = project_exchange(products, block.space.operations, wave.partner,
                                                      full, full, [block], scale, None)[0]
            reserved += block.exchange_matrix.nbytes
        mode = options.grid_mode(samples, table, reserved)
        if mode != "ao":
            if psi is None:
                psi = sample_orbitals(g.grid.integrator, g.k, g.c, orbits.points)
            block.grid_map = DensityMap(orbits, g.dv, psi, g.weights, wave.partner, full, full, block, mode)
        try:
            yield block
        finally:
            block.grid_map = block.exchange_matrix = block.ri_exchange = None


def screen(wave, directions, rhs, tol):
    """Solve corrections in independent irrep coordinates, sharing each block."""
    space = wave.response_space
    sources = [space.pack(wave.induced_response(b[0])) for b in rhs]
    out = np.zeros_like(sources)
    counts = np.zeros(len(directions), int)
    labels, sizes, nrhs, steps = [], [], [], []
    grids, exchanges = [], []
    for block in prepared_blocks(wave, space.blocks(directions)):
        n = block.solve(wave, sources, out, tol)
        grids.append(block.grid_map.mode if block.grid_map is not None else "ao")
        exchanges.append(wave.integrals.exchange if block.ri_exchange is not None else
                         "matrix" if block.exchange_matrix is not None else "ao")
        labels.append(block.label)
        sizes.append(block.size)
        nrhs.append(block.mix.shape[1])
        steps.append(n)
        active = np.linalg.norm(block.mix.reshape(len(directions), -1), axis=1) > 1.e-10
        counts[active] += n
    wave.symmetry_info = dict(symmetry_basis=True, response_irreps=np.asarray(labels, int),
                              symmetry_grid=np.asarray(grids, str), symmetry_exchange=np.asarray(exchanges, str),
                              response_block_sizes=np.asarray(sizes, int),
                              response_block_rhs=np.asarray(nrhs, int),
                              response_block_iterations=np.asarray(steps, int),
                              response_refinements=np.zeros(len(directions), int))
    return [b+space.unpack(x)[None] for b, x in zip(rhs, out)], counts
