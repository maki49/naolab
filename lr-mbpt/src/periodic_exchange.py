"""Ground-state and finite-q exchange on a Gamma-centred BvK mesh."""
import numpy as np

from periodic.mesh import bvk_mesh, fft_indices
from ri.integrals import atom_rows, fit_periodic, split_blocks
from ri.low_rank import exchange_matrix, factor_density, matrix_pairs
from ri.options import ri_options


def spencer_integrals(g, repeat, rows, options, *, comm=None):
    """Primitive RI rows with a Spencer radius set by the BvK volume."""
    return fit_periodic(g.lattice, g.sites, g.species, g.orbital_files, repeat,
                        options, comm, rows=rows)[:2]


def ground_exchange_blocks(g, kernel):
    """Return rank-local signed K(i,j,R) in Ry for unit exchange fraction."""
    from pylri import PeriodicRIExchange

    repeat = bvk_mesh(g.k, g.weights)
    counts = list(map(len, g.channels))
    offsets = np.cumsum([0, *counts])
    rows = atom_rows(len(counts), g.comm)
    begin, end = rows.start, rows.stop
    # P(0,R) = sum_k w_k exp(-ikR) C_occ(k) C_occ(k)^H per spin.
    p = np.empty((*repeat, offsets[end]-offsets[begin], offsets[-1]), complex)
    indices = fft_indices(g.k, repeat)
    p[indices] = .5*g.density_matrices(slice(offsets[begin], offsets[end]))
    p = np.fft.fftn(p, axes=(0, 1, 2), norm="forward")
    if g.domain.sum(int(np.any(abs(p.imag) > 1e-7))):
        raise ValueError("Real LibRI requires a time-reversal symmetric ground-state density")
    p = np.ascontiguousarray(p.real)
    density = dict(split_blocks(p, offsets, rows))
    cs, vs, _, _ = fit_periodic(g.lattice, g.sites, g.species, g.orbital_files, repeat,
                                ri_options(g.input, kernel, g.auxiliary), g.comm)
    ri = PeriodicRIExchange(g.lattice, g.sites, counts, cs, vs, repeat, comm=g.comm, partitioned=True,
                            c_threshold=float(g.input["exx_c_threshold"]), v_threshold=float(g.input["exx_v_threshold"]))
    return ri.apply_exchange(density)


class PeriodicExchange:
    """One active Q-compatible cell shared by all TDA sectors of this ground state."""
    def __init__(self, g, kernel):
        self.mesh = bvk_mesh(g.k, g.weights)
        self.indices = np.rint(g.k*self.mesh).astype(int)
        self.k, self.c, self.comm = g.k, g.c, g.comm
        self.lattice, self.sites, self.species = g.lattice, g.sites, list(g.species)
        self.counts = list(map(len, g.channels))
        self.files = g.orbital_files
        self.options = ri_options(g.input, kernel, g.auxiliary)
        self.ct, self.vt = float(g.input["exx_c_threshold"]), float(g.input["exx_v_threshold"])
        self.repeat = None
        self.weights = g.weights
        self.products = self.window = None

    def trim_products(self, max_bytes):
        """Drop a previous Q's half transforms if the new grid needs the space."""
        if self.products is not None and self.products.nbytes > max_bytes:
            self.products = None
        return self.products.nbytes if self.products is not None else 0

    def pair_products(self, occ, virt, max_bytes):
        """One primitive-cell RI half transform shared across Q and small irreps."""
        from ri.products import PairProducts

        # One pair fit can carry both MO frames. Keep the spin offset
        # distinct even when the two active windows have equal sizes.
        window = slice(None) if self.c.ndim == 4 else slice(occ.start, virt.stop)
        if self.window != window:
            self.products = None
        if self.products is None:
            thresholds = dict(c_threshold=self.ct, v_threshold=self.vt)
            coeff = np.concatenate(self.c, axis=-1) if self.c.ndim == 4 else self.c[:, :, window]
            self.products = PairProducts.fit(self.lattice, self.sites, self.species, self.files,
                                             self.k, self.weights, self.counts, coeff,
                                             self.options, thresholds, self.comm, max_bytes)
            self.window = window
        return self.products

    def low_rank(self, x, partner, occ, virt, max_bytes, spin=None):
        """Primitive-cell exchange on X^T (electron rows, hole columns)."""
        products = self.pair_products(occ, virt, max_bytes)
        if products is None or products.nbytes > max_bytes:
            raise MemoryError("RI half transforms exceed symmetry_memory_mib")
        nk, no, nv = x.shape
        factors = factor_density(x.swapaxes(-1, -2), hermitian=False)
        first = 0 if spin is None else spin*self.c.shape[-1]+occ.start
        h = exchange_matrix(products, factors, partner=partner, holes=slice(first, first+no),
                            electrons=slice(first+no, first+no+nv), pairs=matrix_pairs(nk, self.comm))
        return h.swapaxes(-1, -2)

    def cell_repeat(self, partner):
        delta = self.indices[partner[0]] - self.indices[0]
        return self.mesh//np.gcd(self.mesh, delta)

    def _prepare(self, partner, sectors=None):
        from pylri import PeriodicRIExchange

        repeat = self.cell_repeat(partner)
        same = np.array_equal(repeat, self.repeat)
        if same and sectors == self._sectors:
            return
        # Keep one native context. A symmetry-adapted probe can change
        # sectors without changing the geometry or the fitted RI tensors.
        fit = self._fit if same else None
        self.exchange = self.repeat = self._fit = None
        self.period = self.mesh//repeat
        cells = np.indices(repeat).reshape(3, -1).T
        lattice = repeat[:, None]*self.lattice
        sites = (self.sites + (cells @ self.lattice)[:, None]).reshape(-1, 3)
        counts = self.counts*len(cells)
        self.offsets = np.cumsum([0, *counts])
        self.rows = atom_rows(len(sites), self.comm)
        # The remaining mesh times this cell still gives the full Spencer volume.
        if fit is None:
            fit = fit_periodic(lattice, sites, self.species*len(cells), self.files,
                               self.period, self.options, self.comm)[:2]
        self.exchange = PeriodicRIExchange(lattice, sites, counts, *fit, self.period,
                                           comm=self.comm, partitioned=True, sectors=sectors,
                                           c_threshold=self.ct, v_threshold=self.vt)
        self._sectors = sectors
        self._fit = fit if sectors is not None else None
        self._primitive_layout(cells)
        self.repeat = repeat

    def _primitive_layout(self, cells):
        """Map the native local rows onto the distinct primitive AO rows they cover."""
        nat, nao = len(self.counts), self.c.shape[-2]
        first, stop = self.offsets[self.rows.start], self.offsets[self.rows.stop]
        # A contiguous rank partition can wrap around a primitive-cell boundary.
        self.ao_rows = (first+np.arange(min(stop-first, nao))) % nao
        self.bras = []
        for i in self.rows:
            start = (self.offsets[i]-first) % nao
            self.bras.append(slice(start, start+self.counts[i % nat]))
        self.kets = [slice(self.offsets[j], self.offsets[j+1]) for j in range(nat)]
        self.cells = cells
        self.k_index = np.ravel_multi_index((self.indices % self.mesh).T, self.mesh)
        self.translations = list(np.ndindex(*self.period))
        # Relative primitive translation of (t,i ; s,j,R) is s - t + repeat*R.
        # Cache integer lookups only for the bra cells owned by this rank.
        shifts = np.asarray(self.translations)*(self.mesh//self.period)
        self.relative = {}
        for t in {i//nat for i in self.rows}:
            delta = cells[:, None, :] - cells[t] + shifts
            index = np.ravel_multi_index(np.moveaxis(delta % self.mesh, -1, 0), self.mesh)
            self.relative[t] = index.reshape(len(cells), *self.period)

    def _phase(self, partner):
        # Opposite transfers can share a native geometry but have different phases.
        q = (self.indices[partner[0]]-self.indices[0])/self.mesh
        return np.exp(2j*np.pi*(self.cells @ q))

    def _density(self, x, partner, occ, virt, spin=None):
        c, rows = (self.c if spin is None else self.c[spin]), self.ao_rows
        dm = np.empty((*self.mesh, len(rows), c.shape[1]), complex)
        flat = dm.reshape(len(c), len(rows), c.shape[1])
        for k, K in enumerate(partner):
            flat[self.k_index[k]] = c[k, rows, occ].conj() @ x[k] @ c[K, :, virt].T
        # Hole on the left, electron on the right. The full primitive FFT
        # includes both the remaining k weight and the Q-cell normalization.
        values = np.fft.ifftn(dm, axes=(0, 1, 2)).reshape(flat.shape)
        phase = self._phase(partner)
        nat = len(self.counts)
        pairs = {}
        for i, u in zip(self.rows, self.bras):
            relative = self.relative[i//nat]
            for s, factor in enumerate(phase):
                for j, v in enumerate(self.kets):
                    for r in self.translations:
                        block = values[relative[(s, *r)], u, v]
                        pairs[i, s*nat+j, r] = block if factor == 1 else factor*block
        return pairs

    def _contract(self, pairs):
        for factor, part in ((1., np.real), (1j, np.imag)):
            h = self.exchange.apply_exchange({key: part(p) for key, p in pairs.items()})
            for (i, j, r), value in h.items():
                yield (i, j, tuple(r % self.period)), factor*value

    def _project(self, blocks, partner, occ, virt, count, spin=None):
        c, rows = (self.c if spin is None else self.c[spin]), self.ao_rows
        nat = len(self.counts)
        dm = np.zeros((count, *self.mesh, len(rows), c.shape[1]), complex)
        shape = (count, len(c), len(rows), c.shape[1])
        flat = dm.reshape(shape)
        # Adjoint cell phases. Every repeated primitive bra is counted once
        # across ranks after dividing by the number of Q-cell images.
        phase = self._phase(partner).conj()/len(self.cells)
        for (i, j, r), value in blocks:
            s, b = divmod(j, nat)
            delta = self.relative[i//nat][(s, *r)]
            flat[:, delta, self.bras[i-self.rows.start], self.kets[b]] += phase[s]*value
        h = np.fft.fftn(dm, axes=(1, 2, 3)).reshape(shape)
        return np.stack([c[k, rows, occ].T @ h[:, self.k_index[k]] @ c[K, :, virt].conj()
                         for k, K in enumerate(partner)], axis=1)

    def apply(self, x, partner, occ, virt, spin=None):
        """Rank-local projection of the signed exchange action on directed X."""
        self._prepare(partner)
        pairs = self._density(x, partner, occ, virt, spin)
        return self._project(self._contract(pairs), partner, occ, virt, 1, spin)[0]

    def reduced(self, vectors, partner, occ, virt, stars, actions):
        """Full directed input per column, with selected output sectors only."""
        self._prepare(partner, stars.sectors)
        representatives = {}
        for column, x in enumerate(vectors):
            pairs = self._density(x, partner, occ, virt)
            for key, value in self._contract(pairs):
                if key not in representatives:
                    representatives[key] = np.zeros((len(vectors), *value.shape), complex)
                representatives[key][column] += value
        count = next(iter(actions.values())).shape[1]
        return self._project(stars.restore(representatives, actions), partner, occ, virt, count)
